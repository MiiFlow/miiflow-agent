"""Google Gemini client implementation.

Uses direct REST API calls via httpx instead of the google-genai SDK
for API communication. This allows preserving fields like `thoughtSignature`
on functionCall parts, which the SDK's protobuf layer strips out.

No SDK import is needed — `httpx` handles everything.
"""

import asyncio
import base64
import json
import logging
import re
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from ..models.google import (
    bills_cache_writes,
    supports_temperature,
    thinking_level_for,
    thinking_levels,
)
from ..models.effort import normalize_effort, warn_effort_not_sent

logger = logging.getLogger(__name__)

def _sanitize_tool_name_for_gemini(name: str) -> str:
    """Sanitize tool name to match Gemini's function name requirements.

    Gemini requires function names to:
    - Start with a letter or underscore
    - Contain only: a-z, A-Z, 0-9, _, ., :, -
    - Maximum length of 64 characters
    """
    # Replace invalid characters with underscores
    sanitized = re.sub(r"[^a-zA-Z0-9_.\-:]", "_", name)
    # Collapse multiple underscores
    sanitized = re.sub(r"_+", "_", sanitized)
    # Ensure starts with letter or underscore
    if sanitized and not re.match(r"^[a-zA-Z_]", sanitized):
        sanitized = "_" + sanitized
    # Strip trailing underscores and limit length
    sanitized = sanitized.rstrip("_")[:64]
    return sanitized or "_unnamed"


GEMINI_AVAILABLE = True


from ..core.client import ModelClient
from ..core.exceptions import AuthenticationError, MiiflowLLMError, ProviderError
from ..core.message import DocumentBlock, ImageBlock, Message, MessageRole, TextBlock, VideoBlock
from ..core.metrics import TokenCount
from ..core.schema_normalizer import SchemaMode, normalize_json_schema
from ..utils.document_text import document_to_text
from ..core.stream_normalizer import GeminiStreamNormalizer, gemini_call_id
from ..core.streaming import StreamChunk
from ..utils.image import data_uri_to_base64_and_mimetype, image_url_to_bytes
from ..utils.public_http import public_async_http_client
from ..utils.url_validator import URLSecurityError, validate_external_url

GEMINI_MAX_INLINE_BYTES = 20 * 1024 * 1024


def _estimated_base64_bytes(b64_data: str) -> int:
    """Decoded byte count of a base64 payload without allocating a copy."""
    cleaned = "".join(b64_data.split())
    if not cleaned:
        return 0
    padding = 2 if cleaned.endswith("==") else (1 if cleaned.endswith("=") else 0)
    return max(0, (len(cleaned) * 3) // 4 - padding)


def _http_error(status_code: int, body: str) -> MiiflowLLMError:
    """The typed error for a non-200 Gemini REST response.

    A credential failure is ``AuthenticationError``, not a generic
    ``ProviderError``: it fails every call made with that key, so callers
    looping over work (sweeps, batch jobs) must be able to stop on it rather
    than retry the dead key once per item. Gemini reports a rejected key as
    401/403, and an unrecognised one as 400 with reason ``API_KEY_INVALID``.
    """
    message = f"Gemini API error ({status_code}): {body}"
    if status_code in (401, 403) or "API_KEY_INVALID" in body:
        return AuthenticationError(message, "gemini")
    return ProviderError(message, provider="gemini")


# Base URL for Gemini REST API
_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Safety settings in REST format
_SAFETY_SETTINGS_REST = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]


def _to_camel_case(snake_str: str) -> str:
    """Convert snake_case to camelCase."""
    parts = snake_str.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _convert_to_rest_format(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert internal snake_case message dicts to REST API camelCase format.

    Handles: function_call -> functionCall, function_response -> functionResponse,
    inline_data -> inlineData, mime_type -> mimeType.
    Preserves thought_signature -> thoughtSignature on functionCall parts.
    """
    rest_messages = []
    for msg in messages:
        rest_msg = {"role": msg["role"], "parts": []}
        for part in msg.get("parts", []):
            if "text" in part:
                rest_msg["parts"].append(dict(part))
            elif "function_call" in part:
                fc = part["function_call"]
                rest_fc: Dict[str, Any] = {"name": fc["name"], "args": fc.get("args", {})}
                rest_part: Dict[str, Any] = {"functionCall": rest_fc}
                # thoughtSignature is a sibling of functionCall in the part
                if "thought_signature" in fc:
                    rest_part["thoughtSignature"] = fc["thought_signature"]
                rest_msg["parts"].append(rest_part)
            elif "function_response" in part:
                fr = part["function_response"]
                rest_msg["parts"].append(
                    {"functionResponse": {"name": fr["name"], "response": fr.get("response", {})}}
                )
            elif "inline_data" in part:
                id_part = part["inline_data"]
                rest_msg["parts"].append(
                    {"inlineData": {"mimeType": id_part["mime_type"], "data": id_part["data"]}}
                )
            else:
                # Pass through unknown parts as-is
                rest_msg["parts"].append(part)
        rest_messages.append(rest_msg)
    return rest_messages


#: Shared with ``GeminiStreamNormalizer`` — see ``TokenCount.from_gemini_usage``.
#: Handles both the REST dict and the protobuf SDK object.
extract_usage = TokenCount.from_gemini_usage


def _parse_rest_response(
    data: Dict[str, Any], tool_name_mapping: Dict[str, str]
) -> Tuple[str, List[Dict[str, Any]], TokenCount, Optional[str]]:
    """Parse REST API response JSON.

    Returns (content, tool_calls, usage, finish_reason).
    Extracts thoughtSignature from functionCall parts and stores in function_call_metadata.
    """
    content = ""
    tool_calls: List[Dict[str, Any]] = []
    finish_reason = None

    candidates = data.get("candidates", [])
    if candidates:
        candidate = candidates[0]
        parts = candidate.get("content", {}).get("parts", [])
        for part in parts:
            if "functionCall" in part:
                fc = part["functionCall"]
                gemini_name = fc.get("name", "")
                original_name = tool_name_mapping.get(gemini_name, gemini_name)
                tool_call: Dict[str, Any] = {
                    "id": gemini_call_id(fc.get("id")),
                    "type": "function",
                    "function": {
                        "name": original_name,
                        "arguments": fc.get("args", {}),
                    },
                    "function_call_metadata": {
                        "gemini_function_name": gemini_name,
                    },
                }
                # thoughtSignature is a sibling of functionCall in the part,
                # not nested inside functionCall.
                if "thoughtSignature" in part:
                    tool_call["function_call_metadata"]["thought_signature"] = part[
                        "thoughtSignature"
                    ]
                tool_calls.append(tool_call)
            elif "text" in part:
                content += part["text"]

        finish_reason = candidate.get("finishReason")

    usage = extract_usage(data.get("usageMetadata"))

    return content, tool_calls, usage, finish_reason


class GeminiClient(ModelClient):
    """Google Gemini client implementation using direct REST API calls."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        **kwargs,
    ):
        if not GEMINI_AVAILABLE:
            raise ImportError(
                "google-genai is required for Gemini. Install with: pip install google-genai"
            )

        # The thinking depth for every request this client sends, sent as
        # `thinkingConfig.thinkingLevel`. Same delivery path and name as
        # `AnthropicClient.effort` and `OpenAIClient.effort` -- a model_config
        # key spread into the constructor -- so an assistant's `effort` means
        # the same thing on every provider. Before, the base class absorbed it
        # and every request ran at the model's default, which on 3.1 Pro is
        # `high`: full-depth thinking before the first output token.
        # Normalised and never refused (`models.effort`), as on every
        # provider: a stored "Medium" means `medium`, and an unknown value is
        # dropped with a warning when the level is resolved below.
        self.effort: Optional[str] = normalize_effort(kwargs.pop("effort", None))
        # Accepted for parity with OpenAIClient. There is no per-call channel
        # here, so the configured effort always applies.
        kwargs.pop("effort_overrides_call", None)

        super().__init__(
            model=model, api_key=api_key, timeout=timeout, max_retries=max_retries, **kwargs
        )

        if not api_key:
            raise AuthenticationError("Gemini API key is required")

        self.provider_name = "gemini"

        # Stream normalizer for unified streaming handling
        self._stream_normalizer = GeminiStreamNormalizer()

        # Tool name mapping: sanitized_name -> original_name
        self._tool_name_mapping: Dict[str, str] = {}

        self._thinking_level: Optional[str] = self._resolve_thinking_level()

    def _resolve_thinking_level(self) -> Optional[str]:
        """The `thinkingLevel` to send, or None to leave the model's default.

        Resolved once: the model is fixed for the client's life. The mapping
        is `models.google.thinking_level_for`: on the scale as is, below it to
        the lowest level, above it (or on an uncatalogued model) not sent.
        Not sending is warned once, as on every provider (`models.effort`).
        Unlike the others, an empty (uncatalogued) scale warns too: on 3.1 Pro
        the default is the most expensive level, so a dropped `effort` is a
        latency regression someone should be able to find.
        """
        if not self.effort:
            return None
        level = thinking_level_for(self.model, self.effort)
        if level is None:
            warn_effort_not_sent("gemini", self.model, self.effort, thinking_levels(self.model))
        return level

    def _request_thinking_level(self, kwargs: Dict[str, Any]) -> Optional[str]:
        """The level for one request: the model's lowest when the caller
        passes ``thinking_disabled=True``, else the configured one.

        ``thinking_disabled`` is the provider-neutral "no thinking" switch
        (context compression, the eval judge). Gemini 3 has no off switch,
        and leaving the field out would think at the default -- `high` on
        3.1 Pro -- so the lowest level is the nearest thing. Popped so it
        never reaches anything else.
        """
        if kwargs.pop("thinking_disabled", False):
            return thinking_level_for(self.model, "none") or self._thinking_level
        return self._thinking_level

    def _request_cache_control(self, kwargs: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """The `cacheControl` for one request, or None to leave Google's default.

        ``cache_writes=False`` says the prompt will not be sent again, so
        writing it to the cache only adds the 1.25x write price. Reads of an
        existing entry still work. Sent only to models whose writes are billed.
        Popped so it never reaches anything else.
        """
        if kwargs.pop("cache_writes", True) or not bills_cache_writes(self.model):
            return None
        return {"mode": "OFF"}

    # ------------------------------------------------------------------
    # REST API URL builders
    # ------------------------------------------------------------------

    def _build_rest_url(self, streaming: bool = False) -> str:
        """Build the REST API endpoint URL.

        The API key is NOT in the URL — it goes in the `x-goog-api-key` header
        (see `_auth_headers`). A key in the query string is echoed by every
        httpx INFO log line, every traceback, and every proxy access log, which
        is how platform credentials end up in log aggregators.
        """
        # Strip "models/" prefix if present — the SDK accepted both formats
        # but the REST URL already includes /models/ in the path.
        model = self.model
        if model.startswith("models/"):
            model = model[len("models/"):]
        if streaming:
            return f"{_GEMINI_API_BASE}/models/{model}:streamGenerateContent?alt=sse"
        return f"{_GEMINI_API_BASE}/models/{model}:generateContent"

    def _auth_headers(self) -> Dict[str, str]:
        """Credential header for the Generative Language REST API."""
        return {"x-goog-api-key": self.api_key}

    # ------------------------------------------------------------------
    # Request body builders
    # ------------------------------------------------------------------

    def _build_generation_config_rest(
        self,
        temperature: float,
        max_tokens: Optional[int],
        json_schema: Optional[Dict[str, Any]] = None,
        thinking_level: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build generationConfig in REST format.

        `temperature` is omitted on models that deprecated the sampling
        parameters (Gemini 3.6 Flash / 3.5 Flash-Lite and later). Those models
        accept the field and ignore it, so sending it never errors — it just
        puts a value on the wire that reads as configuration and controls
        nothing. Thinking depth is `thinkingLevel`: ``thinking_level``, which
        `achat` and `astream_chat` both take from `_request_thinking_level`,
        so the two paths think at the same depth.
        """
        config: Dict[str, Any] = {
            "maxOutputTokens": max_tokens or 8192,
        }
        if supports_temperature(self.model):
            config["temperature"] = temperature
        if thinking_level:
            config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        if json_schema:
            config["responseMimeType"] = "application/json"
            config["responseSchema"] = normalize_json_schema(json_schema, SchemaMode.GEMINI_COMPAT)
        return config

    def _build_tools_rest(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build tools/functionDeclarations in REST format."""
        self._tool_name_mapping.clear()

        function_declarations = []
        for tool in tools:
            original_name = tool["name"]
            sanitized_name = _sanitize_tool_name_for_gemini(original_name)
            if sanitized_name != original_name:
                self._tool_name_mapping[sanitized_name] = original_name

            normalized_parameters = normalize_json_schema(
                tool["parameters"], SchemaMode.GEMINI_COMPAT
            )
            function_declarations.append(
                {
                    "name": sanitized_name,
                    "description": tool["description"],
                    "parameters": normalized_parameters,
                }
            )
        return [{"functionDeclarations": function_declarations}]

    def _build_rest_request_body(
        self,
        gemini_messages: List[Dict[str, Any]],
        generation_config: Dict[str, Any],
        tools: Optional[List[Dict[str, Any]]] = None,
        system_instruction: Optional[str] = None,
        cache_control: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Build the full REST API request body."""
        rest_contents = _convert_to_rest_format(gemini_messages)

        body: Dict[str, Any] = {
            "contents": rest_contents,
            "generationConfig": generation_config,
            "safetySettings": _SAFETY_SETTINGS_REST,
        }
        if tools:
            body["tools"] = tools
        if system_instruction:
            body["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }
        if cache_control:
            body["cacheControl"] = cache_control
        return body

    # ------------------------------------------------------------------
    # Helpers shared between achat/astream_chat
    # ------------------------------------------------------------------

    def _get_finish_reason_name(self, finish_reason: Any) -> Optional[str]:
        """Safely extract finish_reason name, handling both enum and string values."""
        if finish_reason is None:
            return None
        if isinstance(finish_reason, str):
            return finish_reason
        if hasattr(finish_reason, "name"):
            return finish_reason.name
        if isinstance(finish_reason, int):
            return f"UNKNOWN_{finish_reason}"
        return str(finish_reason)

    def convert_schema_to_provider_format(self, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Convert universal schema to Gemini format."""
        normalized_parameters = normalize_json_schema(schema["parameters"], SchemaMode.GEMINI_COMPAT)
        return {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": normalized_parameters,
        }

    def _extract_system_instruction(self, messages: List[Message]) -> Optional[str]:
        """Extract system instruction from messages."""
        system_parts = []
        for message in messages:
            if message.role == MessageRole.SYSTEM:
                if isinstance(message.content, str):
                    system_parts.append(message.content)
                elif isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            system_parts.append(block.text)
        if system_parts:
            return "\n\n".join(system_parts)
        return None

    async def _convert_document_block(
        self, block: DocumentBlock
    ) -> List[Dict[str, Any]]:
        """Convert a DocumentBlock into Gemini parts.

        Gemini natively understands ``application/pdf`` in ``inline_data`` up to
        20 MiB (including scanned/image-only PDFs, tables, and visual layout).
        Oversized PDFs (>20 MiB) and non-PDF documents fall back to text extraction.
        """
        url = block.document_url or ""
        normalized_type = (block.document_type or "").strip().lower()
        is_pdf = normalized_type in ("pdf", "application/pdf") or url.startswith(
            "data:application/pdf"
        )
        fallback_type = "pdf" if is_pdf else block.document_type
        file_size = (block.metadata or {}).get("file_size")

        def _pdf_parts(b64_data: str) -> List[Dict[str, Any]]:
            result: List[Dict[str, Any]] = [
                {"inline_data": {"mime_type": "application/pdf", "data": b64_data}}
            ]
            if block.filename:
                result.append({"text": f"[Attached PDF: {block.filename}]"})
            return result

        if url.startswith("data:"):
            try:
                b64_data, mime_type = data_uri_to_base64_and_mimetype(url)
                b64_clean = "".join(b64_data.split())
                decoded_len = _estimated_base64_bytes(b64_clean)
                effective_size = (
                    max(int(file_size), decoded_len)
                    if isinstance(file_size, (int, float))
                    else decoded_len
                )
                if (
                    (is_pdf or mime_type == "application/pdf")
                    and mime_type == "application/pdf"
                    and 0 < effective_size <= GEMINI_MAX_INLINE_BYTES
                ):
                    return _pdf_parts(b64_clean)
            except ValueError:
                pass
        elif is_pdf and url:
            if not (
                isinstance(file_size, (int, float))
                and file_size > GEMINI_MAX_INLINE_BYTES
            ):
                is_valid, error_msg = validate_external_url(url)
                if not is_valid:
                    return [
                        {
                            "text": (
                                f"[Error processing document"
                                f"{' ' + block.filename if block.filename else ''}: "
                                f"{URLSecurityError(f'URL security check failed: {error_msg}')}]"
                            )
                        }
                    ]
                try:
                    oversize = False
                    chunks: List[bytes] = []
                    total = 0
                    async with public_async_http_client(
                        timeout=self.timeout, follow_redirects=True
                    ) as client:
                        async with client.stream("GET", url) as response:
                            final_url = str(getattr(response, "url", "") or url)
                            if final_url != url:
                                final_ok, final_err = validate_external_url(final_url)
                                if not final_ok:
                                    raise URLSecurityError(
                                        f"Redirect URL security check failed: {final_err}"
                                    )
                            response.raise_for_status()
                            content_length = response.headers.get("content-length")
                            if content_length and content_length.isdigit():
                                if int(content_length) > GEMINI_MAX_INLINE_BYTES:
                                    oversize = True
                            if not oversize:
                                async for chunk in response.aiter_bytes(chunk_size=16384):
                                    total += len(chunk)
                                    if total > GEMINI_MAX_INLINE_BYTES:
                                        oversize = True
                                        break
                                    chunks.append(chunk)
                    if not oversize:
                        pdf_bytes = b"".join(chunks)
                        if pdf_bytes.startswith(b"%PDF-"):
                            return _pdf_parts(
                                base64.b64encode(pdf_bytes).decode("ascii")
                            )
                except Exception as exc:  # noqa: BLE001
                    return [
                        {
                            "text": (
                                f"[Error processing document"
                                f"{' ' + block.filename if block.filename else ''}: {exc}]"
                            )
                        }
                    ]

        text = await asyncio.to_thread(
            document_to_text, url, fallback_type, block.filename
        )
        return [{"text": text}]

    async def _convert_messages_to_gemini_format(
        self, messages: List[Message]
    ) -> List[Dict[str, Any]]:
        """Convert messages to Gemini format (async to support URL downloads).

        Consolidates consecutive USER messages into a single message, ensuring images
        come before text (as required by Gemini API).

        Image data is base64-encoded for the REST API.

        Note: System messages are handled separately via _extract_system_instruction()
        and passed to the model via the systemInstruction parameter.
        """
        gemini_messages: List[Dict[str, Any]] = []

        for message in messages:
            # Skip system messages - they're handled via system_instruction parameter
            if message.role == MessageRole.SYSTEM:
                continue
            elif message.role == MessageRole.USER:
                parts: List[Dict[str, Any]] = []

                if isinstance(message.content, str):
                    parts.append({"text": message.content})
                elif isinstance(message.content, list):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            parts.append({"text": block.text})
                        elif isinstance(block, ImageBlock):
                            try:
                                image_bytes, mime_type = await image_url_to_bytes(
                                    block.image_url, timeout=self.timeout, resize=True
                                )
                                # REST API needs base64 string
                                b64_data = base64.b64encode(image_bytes).decode("utf-8")
                                parts.append(
                                    {"inline_data": {"mime_type": mime_type, "data": b64_data}}
                                )
                            except Exception as e:
                                parts.append(
                                    {
                                        "text": f"[Image failed to load: {block.image_url}. Error: {str(e)}]"
                                    }
                                )
                        elif isinstance(block, VideoBlock):
                            try:
                                video_bytes, sniffed_mime = await image_url_to_bytes(
                                    block.video_url, timeout=self.timeout, resize=False
                                )
                                # Cap inline at 20 MiB. Gemini supports media inline up to ~20MB
                                # in a single request; larger files require the Files API (out of scope v1).
                                if len(video_bytes) > GEMINI_MAX_INLINE_BYTES:
                                    parts.append(
                                        {
                                            "text": (
                                                f"[Video too large to inline: {block.video_url} "
                                                f"— {len(video_bytes)} bytes exceeds 20MB cap.]"
                                            )
                                        }
                                    )
                                else:
                                    mime_type = block.mime_type or sniffed_mime or "video/mp4"
                                    b64_data = base64.b64encode(video_bytes).decode("utf-8")
                                    parts.append(
                                        {"inline_data": {"mime_type": mime_type, "data": b64_data}}
                                    )
                            except Exception as e:
                                parts.append(
                                    {
                                        "text": f"[Video failed to load: {block.video_url}. Error: {str(e)}]"
                                    }
                                )
                        elif isinstance(block, DocumentBlock):
                            parts.extend(await self._convert_document_block(block))

                # Consolidate consecutive USER messages
                if gemini_messages and gemini_messages[-1]["role"] == "user":
                    existing_parts = gemini_messages[-1]["parts"]
                    all_images = [p for p in existing_parts if "inline_data" in p]
                    all_text = [p for p in existing_parts if "text" in p]
                    all_images.extend([p for p in parts if "inline_data" in p])
                    all_text.extend([p for p in parts if "text" in p])
                    gemini_messages[-1]["parts"] = all_images + all_text
                else:
                    gemini_messages.append({"role": "user", "parts": parts})

            elif message.role == MessageRole.ASSISTANT:
                # Preserve signed parts exactly: coalescing text or moving a
                # signature onto another part invalidates Gemini continuation.
                original_parts = (message.metadata or {}).get("gemini_content_parts")
                if original_parts:
                    gemini_messages.append({"role": "model", "parts": original_parts})
                    continue
                parts = []

                if message.content:
                    if isinstance(message.content, str):
                        parts.append({"text": message.content})
                    elif isinstance(message.content, list):
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                parts.append({"text": block.text})

                # Add function calls if present (for multi-turn with tool use)
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        # A call another provider executed server-side (native
                        # MCP) has no Gemini equivalent and no local
                        # function_response to pair with — a thread whose model
                        # was switched mid-conversation carries them in its
                        # history. Drop it rather than replaying it as an
                        # ordinary function_call, which would teach the model
                        # the tool is callable here when it is not.
                        if isinstance(tool_call, dict) and tool_call.get("type") == "mcp_function":
                            continue
                        if isinstance(tool_call, dict):
                            func_name = tool_call.get("function", {}).get(
                                "name"
                            ) or tool_call.get("name")
                            func_args = tool_call.get("function", {}).get(
                                "arguments"
                            ) or tool_call.get("arguments", {})
                            if isinstance(func_args, str):
                                try:
                                    func_args = json.loads(func_args)
                                except json.JSONDecodeError:
                                    func_args = {}

                            # Use gemini_function_name from metadata if available
                            metadata = tool_call.get("function_call_metadata", {})
                            gemini_name = metadata.get("gemini_function_name", func_name)
                        else:
                            func_name = getattr(tool_call, "name", None) or getattr(
                                getattr(tool_call, "function", None), "name", None
                            )
                            func_args = getattr(tool_call, "arguments", {}) or getattr(
                                getattr(tool_call, "function", None), "arguments", {}
                            )
                            metadata = {}
                            gemini_name = func_name

                        if func_name:
                            fc_part: Dict[str, Any] = {
                                "name": gemini_name,
                                "args": func_args if isinstance(func_args, dict) else {},
                            }
                            # Preserve thought_signature from metadata
                            thought_sig = metadata.get("thought_signature")
                            if thought_sig:
                                fc_part["thought_signature"] = thought_sig
                            parts.append({"function_call": fc_part})

                if parts:
                    gemini_messages.append({"role": "model", "parts": parts})
                elif not message.content and not message.tool_calls:
                    gemini_messages.append({"role": "model", "parts": [{"text": ""}]})

            elif message.role == MessageRole.TOOL:
                tool_name = getattr(message, "name", None) or "tool_result"

                # Structured tool result: convert to function_response + extra
                # inline_data parts for images/videos so Gemini sees the pixels.
                # Gemini allows function_response and inline_data parts in the
                # same user message's parts array.
                extra_parts: List[Dict[str, Any]] = []
                if isinstance(message.content, list):
                    text_chunks: List[str] = []

                    # Fetch image/video bytes in parallel — single tool results
                    # with 10 creatives would otherwise serialize 10× the network
                    # round-trip. Preserve order so parts match block order.
                    async def _fetch_image(block: "ImageBlock") -> Dict[str, Any]:
                        try:
                            image_bytes, mime_type = await image_url_to_bytes(
                                block.image_url, timeout=self.timeout, resize=True
                            )
                            b64_data = base64.b64encode(image_bytes).decode("utf-8")
                            return {
                                "part": {
                                    "inline_data": {"mime_type": mime_type, "data": b64_data}
                                }
                            }
                        except Exception as e:
                            return {
                                "text": f"[Image failed to load: {block.image_url}. Error: {str(e)}]"
                            }

                    async def _fetch_video(block: "VideoBlock") -> Dict[str, Any]:
                        try:
                            video_bytes, sniffed_mime = await image_url_to_bytes(
                                block.video_url, timeout=self.timeout, resize=False
                            )
                            if len(video_bytes) > GEMINI_MAX_INLINE_BYTES:
                                return {
                                    "text": (
                                        f"[Video too large to inline: {block.video_url} "
                                        f"— {len(video_bytes)} bytes exceeds 20MB cap.]"
                                    )
                                }
                            mime_type = block.mime_type or sniffed_mime or "video/mp4"
                            b64_data = base64.b64encode(video_bytes).decode("utf-8")
                            return {
                                "part": {
                                    "inline_data": {"mime_type": mime_type, "data": b64_data}
                                }
                            }
                        except Exception as e:
                            return {
                                "text": f"[Video failed to load: {block.video_url}. Error: {str(e)}]"
                            }

                    async def _fetch_document(block: "DocumentBlock") -> Dict[str, Any]:
                        doc_parts = await self._convert_document_block(block)
                        inline_parts = [p for p in doc_parts if "inline_data" in p]
                        texts = [p["text"] for p in doc_parts if "text" in p and p["text"]]
                        out: Dict[str, Any] = {}
                        if inline_parts:
                            out["parts"] = inline_parts
                        if texts:
                            out["text"] = "\n".join(texts)
                        return out

                    fetch_tasks: List[Any] = []
                    block_kinds: List[str] = []  # parallel tracker: "text", "image", "video", "document"
                    text_indices: List[str] = []  # pre-fetch text entries
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            block_kinds.append("text")
                            text_indices.append(block.text or "")
                            fetch_tasks.append(None)
                        elif isinstance(block, ImageBlock):
                            block_kinds.append("image")
                            text_indices.append("")
                            fetch_tasks.append(_fetch_image(block))
                        elif isinstance(block, VideoBlock):
                            block_kinds.append("video")
                            text_indices.append("")
                            fetch_tasks.append(_fetch_video(block))
                        elif isinstance(block, DocumentBlock):
                            block_kinds.append("document")
                            text_indices.append("")
                            fetch_tasks.append(_fetch_document(block))
                        else:
                            block_kinds.append("skip")
                            text_indices.append("")
                            fetch_tasks.append(None)

                    awaitables = [t for t in fetch_tasks if t is not None]
                    fetched = (
                        await asyncio.gather(*awaitables) if awaitables else []
                    )
                    fetched_iter = iter(fetched)
                    for kind, preset_text in zip(block_kinds, text_indices):
                        if kind == "text":
                            if preset_text:
                                text_chunks.append(preset_text)
                            continue
                        if kind in ("image", "video", "document"):
                            outcome = next(fetched_iter)
                            if "part" in outcome:
                                extra_parts.append(outcome["part"])
                            if "parts" in outcome:
                                extra_parts.extend(outcome["parts"])
                            if "text" in outcome:
                                text_chunks.append(outcome["text"])

                    result_content = "\n".join(text_chunks) if text_chunks else "[see attached media]"
                else:
                    result_content = (
                        message.content
                        if isinstance(message.content, str)
                        else str(message.content)
                    )

                function_response_part = {
                    "function_response": {
                        "name": tool_name,
                        "response": {"result": result_content},
                    }
                }

                if gemini_messages and gemini_messages[-1]["role"] == "user":
                    has_function_response = any(
                        "function_response" in p for p in gemini_messages[-1]["parts"]
                    )
                    if has_function_response:
                        gemini_messages[-1]["parts"].append(function_response_part)
                        gemini_messages[-1]["parts"].extend(extra_parts)
                    else:
                        gemini_messages.append(
                            {
                                "role": "user",
                                "parts": [function_response_part, *extra_parts],
                            }
                        )
                else:
                    gemini_messages.append(
                        {
                            "role": "user",
                            "parts": [function_response_part, *extra_parts],
                        }
                    )

        return gemini_messages

    # ------------------------------------------------------------------
    # achat – non-streaming
    # ------------------------------------------------------------------

    async def achat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Send chat completion request to Gemini via REST API."""
        try:
            system_instruction = self._extract_system_instruction(messages)
            gemini_messages = await self._convert_messages_to_gemini_format(messages)

            if not gemini_messages:
                raise ProviderError(
                    "No user or assistant messages provided to Gemini", provider="gemini"
                )

            # Validate json_schema + tools mutual exclusivity
            if json_schema and tools:
                raise ProviderError(
                    "Gemini does not support JSON schema with function calling. "
                    "Use either json_schema OR tools, not both.",
                    provider="gemini",
                )

            gen_config = self._build_generation_config_rest(
                temperature,
                max_tokens,
                json_schema,
                thinking_level=self._request_thinking_level(kwargs),
            )
            rest_tools = self._build_tools_rest(tools) if tools else None
            body = self._build_rest_request_body(
                gemini_messages,
                gen_config,
                rest_tools,
                system_instruction,
                cache_control=self._request_cache_control(kwargs),
            )

            url = self._build_rest_url(streaming=False)

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=body, headers=self._auth_headers())
                if resp.status_code != 200:
                    raise _http_error(resp.status_code, resp.text)
                data = resp.json()

            content, tool_calls, usage, finish_reason = _parse_rest_response(
                data, self._tool_name_mapping
            )

            response_message = Message(
                role=MessageRole.ASSISTANT,
                content=content,
                tool_calls=tool_calls if tool_calls else None,
            )

            from ..core.client import ChatResponse

            return ChatResponse(
                message=response_message,
                usage=usage,
                model=self.model,
                provider=self.provider_name,
                finish_reason=self._get_finish_reason_name(finish_reason),
            )

        except MiiflowLLMError:
            raise
        except Exception as e:
            raise ProviderError(f"Gemini API error: {e}", provider="gemini")

    # ------------------------------------------------------------------
    # astream_chat – SSE streaming
    # ------------------------------------------------------------------

    async def astream_chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> AsyncIterator:
        """Send streaming chat completion request to Gemini via REST SSE API."""
        try:
            system_instruction = self._extract_system_instruction(messages)
            gemini_messages = await self._convert_messages_to_gemini_format(messages)

            if not gemini_messages:
                raise ProviderError(
                    "No user or assistant messages provided to Gemini", provider="gemini"
                )

            if json_schema and tools:
                raise ProviderError(
                    "Gemini does not support JSON mode with function calling. "
                    "Use either json_mode/json_schema OR tools, not both.",
                    provider="gemini",
                )

            gen_config = self._build_generation_config_rest(
                temperature,
                max_tokens,
                json_schema,
                thinking_level=self._request_thinking_level(kwargs),
            )
            rest_tools = self._build_tools_rest(tools) if tools else None
            body = self._build_rest_request_body(
                gemini_messages,
                gen_config,
                rest_tools,
                system_instruction,
                cache_control=self._request_cache_control(kwargs),
            )

            url = self._build_rest_url(streaming=True)

            # Reset stream state for new streaming session
            self._stream_normalizer.reset_state()

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", url, json=body, headers=self._auth_headers()
                ) as resp:
                    if resp.status_code != 200:
                        error_body = await resp.aread()
                        raise _http_error(resp.status_code, error_body.decode())

                    async for chunk_dict in self._parse_sse_stream(resp):
                        # Feed dict chunks to normalizer
                        for normalized_chunk in self._stream_normalizer.normalize_ordered_chunks(chunk_dict):

                            # Map tool names back to original names
                            if normalized_chunk.tool_calls:
                                for tool_call in normalized_chunk.tool_calls:
                                    func_data = tool_call.get("function", {})
                                    if func_data.get("name"):
                                        original_name = self._tool_name_mapping.get(
                                            func_data["name"], func_data["name"]
                                        )
                                        func_data["name"] = original_name

                            yield normalized_chunk

        except MiiflowLLMError:
            raise
        except Exception as e:
            raise ProviderError(f"Gemini streaming error: {e}", provider="gemini")

    async def _parse_sse_stream(
        self, response: httpx.Response
    ) -> AsyncIterator[Dict[str, Any]]:
        """Parse SSE stream from Gemini REST API.

        Yields parsed JSON dicts from `data: {...}` lines.
        """
        buffer = ""
        async for line in response.aiter_lines():
            line = line.strip()
            if line.startswith("data: "):
                json_str = line[6:]  # strip "data: " prefix
                if json_str:
                    try:
                        yield json.loads(json_str)
                    except json.JSONDecodeError:
                        # Accumulate partial JSON across lines (shouldn't happen
                        # with Gemini SSE, but be defensive)
                        buffer += json_str
                        try:
                            yield json.loads(buffer)
                            buffer = ""
                        except json.JSONDecodeError:
                            pass
            elif not line and buffer:
                # Empty line after accumulated buffer
                try:
                    yield json.loads(buffer)
                except json.JSONDecodeError:
                    pass
                buffer = ""
