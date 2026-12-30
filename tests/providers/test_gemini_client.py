"""Tests for Gemini provider client."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from miiflow_agent.core import Message, MessageRole, TokenCount, StreamChunk, ChatResponse


# Patch GEMINI_AVAILABLE to True so GeminiClient can be instantiated
# even when google-genai is not installed
@pytest.fixture(autouse=True)
def mock_gemini_available():
    """Mock GEMINI_AVAILABLE for all tests."""
    with patch("miiflow_agent.providers.gemini_client.GEMINI_AVAILABLE", True):
        yield


def _make_rest_response(
    text="",
    function_calls=None,
    finish_reason="STOP",
    prompt_tokens=12,
    completion_tokens=18,
    total_tokens=30,
):
    """Build a Gemini REST API response dict.

    function_calls: list of dicts. Each dict may contain a special
    "thoughtSignature" key which will be placed as a sibling of
    "functionCall" in the part (matching the real API structure).
    """
    parts = []
    if text:
        parts.append({"text": text})
    for fc in function_calls or []:
        fc = dict(fc)  # shallow copy
        part: dict = {}
        # Extract thoughtSignature — it's a sibling of functionCall, not nested inside
        thought_sig = fc.pop("thoughtSignature", None)
        part["functionCall"] = fc
        if thought_sig is not None:
            part["thoughtSignature"] = thought_sig
        parts.append(part)
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": total_tokens,
        },
    }


def _mock_httpx_response(data, status_code=200):
    """Create a mock httpx.Response for non-streaming calls."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = data
    resp.text = json.dumps(data)
    return resp


class TestGeminiClient:
    """Test suite for Gemini client."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        from miiflow_agent.providers.gemini_client import GeminiClient

        client = GeminiClient(model="gemini-3.8-flash", api_key="test-key", timeout=30.0)
        return client

    @pytest.mark.asyncio
    async def test_client_initialization(self, client):
        """Test client initialization."""
        assert client.model == "gemini-3.8-flash"
        assert client.api_key == "test-key"
        assert client.timeout == 30.0
        assert client.provider_name == "gemini"

    @pytest.mark.asyncio
    async def test_chat_completion_success(self, client, sample_messages):
        """Test successful chat completion via REST API."""
        rest_data = _make_rest_response(text="Hello from Gemini!")

        mock_resp = _mock_httpx_response(rest_data)

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            response = await client.achat(sample_messages)

        assert isinstance(response, ChatResponse)
        assert response.message.role == MessageRole.ASSISTANT
        assert response.message.content == "Hello from Gemini!"
        assert response.usage.prompt_tokens == 12
        assert response.usage.completion_tokens == 18
        assert response.usage.total_tokens == 30
        assert response.model == "gemini-3.8-flash"
        assert response.provider == "gemini"
        assert response.finish_reason == "STOP"

    @pytest.mark.asyncio
    async def test_chat_with_tool_calls(self, client, sample_messages):
        """Test chat completion with function calls."""
        rest_data = _make_rest_response(
            function_calls=[
                {"name": "get_weather", "args": {"city": "Tokyo"}}
            ]
        )

        mock_resp = _mock_httpx_response(rest_data)

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        tools = [
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            response = await client.achat(sample_messages, tools=tools)

        assert response.message.tool_calls is not None
        assert len(response.message.tool_calls) == 1
        tc = response.message.tool_calls[0]
        assert tc["function"]["name"] == "get_weather"
        assert tc["function"]["arguments"] == {"city": "Tokyo"}

    @pytest.mark.asyncio
    async def test_thought_signature_round_trip(self, client):
        """Test that thought_signature is captured from response and preserved in next request."""
        # Step 1: API returns a functionCall with thoughtSignature
        rest_data = _make_rest_response(
            function_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "Tokyo"},
                    "thoughtSignature": "abc123sig",
                }
            ]
        )

        mock_resp = _mock_httpx_response(rest_data)

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        tools = [
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            response = await client.achat(
                [Message.user("What is the weather in Tokyo?")], tools=tools
            )

        # Verify thought_signature is captured in function_call_metadata
        tc = response.message.tool_calls[0]
        assert tc["function_call_metadata"]["thought_signature"] == "abc123sig"
        assert tc["function_call_metadata"]["gemini_function_name"] == "get_weather"

        # Step 2: Build multi-turn conversation with the tool call result
        # The assistant message carries the tool_calls with metadata
        assistant_msg = response.message
        tool_result_msg = Message(
            role=MessageRole.TOOL,
            content="Sunny, 25C",
            name="get_weather",
        )

        messages = [
            Message.user("What is the weather in Tokyo?"),
            assistant_msg,
            tool_result_msg,
        ]

        # Convert to Gemini format and verify thought_signature is preserved
        gemini_msgs = await client._convert_messages_to_gemini_format(messages)

        # Find the model message with function_call
        model_msg = next(m for m in gemini_msgs if m["role"] == "model")
        fc_part = next(p for p in model_msg["parts"] if "function_call" in p)

        assert fc_part["function_call"]["thought_signature"] == "abc123sig"

        # Step 3: Verify the REST format conversion preserves it as camelCase
        from miiflow_agent.providers.gemini_client import _convert_to_rest_format

        rest_msgs = _convert_to_rest_format(gemini_msgs)
        rest_model_msg = next(m for m in rest_msgs if m["role"] == "model")
        rest_fc_part = next(p for p in rest_model_msg["parts"] if "functionCall" in p)

        # thoughtSignature is a sibling of functionCall, not nested inside
        assert rest_fc_part["thoughtSignature"] == "abc123sig"

    @pytest.mark.asyncio
    async def test_stream_chat_success(self, client, sample_messages):
        """Test successful streaming chat via SSE."""
        # Build SSE data lines
        chunk1_data = _make_rest_response(text="Hello", finish_reason=None)
        chunk2_data = _make_rest_response(text=" from Gemini!", finish_reason="STOP")

        sse_lines = [
            f"data: {json.dumps(chunk1_data)}",
            "",
            f"data: {json.dumps(chunk2_data)}",
            "",
        ]

        # Create async line iterator
        async def aiter_lines():
            for line in sse_lines:
                yield line

        mock_stream_resp = MagicMock()
        mock_stream_resp.status_code = 200
        mock_stream_resp.aiter_lines = aiter_lines
        mock_stream_resp.__aenter__ = AsyncMock(return_value=mock_stream_resp)
        mock_stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            chunks = []
            async for chunk in client.astream_chat(sample_messages):
                chunks.append(chunk)

        assert len(chunks) >= 2
        content_chunks = [c for c in chunks if c.delta]
        full_content = "".join(c.delta for c in content_chunks)
        assert "Hello" in full_content
        assert "from Gemini!" in full_content

        # Verify final chunk has finish_reason
        final_chunk = chunks[-1]
        assert final_chunk.finish_reason == "STOP"

    @pytest.mark.asyncio
    async def test_stream_with_thought_signature(self, client):
        """Test that streaming captures thought_signature from functionCall."""
        chunk_data = _make_rest_response(
            function_calls=[
                {
                    "name": "search",
                    "args": {"query": "test"},
                    "thoughtSignature": "stream_sig_456",
                }
            ],
            finish_reason="STOP",
        )

        sse_lines = [f"data: {json.dumps(chunk_data)}", ""]

        async def aiter_lines():
            for line in sse_lines:
                yield line

        mock_stream_resp = MagicMock()
        mock_stream_resp.status_code = 200
        mock_stream_resp.aiter_lines = aiter_lines
        mock_stream_resp.__aenter__ = AsyncMock(return_value=mock_stream_resp)
        mock_stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        tools = [
            {
                "name": "search",
                "description": "Search",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            }
        ]

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            chunks = []
            async for chunk in client.astream_chat(
                [Message.user("search for test")], tools=tools
            ):
                chunks.append(chunk)

        # Find chunk with tool calls
        tc_chunks = [c for c in chunks if c.tool_calls]
        assert len(tc_chunks) >= 1

        tc = tc_chunks[0].tool_calls[0]
        assert tc["function_call_metadata"]["thought_signature"] == "stream_sig_456"

    @pytest.mark.asyncio
    async def test_stream_truncation_reaches_consumer_as_length(self, client, sample_messages):
        """Gemini spells truncation "MAX_TOKENS" on the wire. It must survive the
        client untouched and canonicalize to the "length" the ReAct loop checks —
        otherwise a cut-off answer is committed as complete (the gap found while
        double-checking Gemini after the Responses-API fix)."""
        from miiflow_agent.core.streaming import canonical_finish_reason

        # Gemini repeats running totals on every chunk (they only grow).
        chunk1_data = _make_rest_response(
            text="The answer is", finish_reason=None, prompt_tokens=12, completion_tokens=3, total_tokens=15
        )
        chunk2_data = _make_rest_response(
            text=" cut off mid", finish_reason="MAX_TOKENS", prompt_tokens=12, completion_tokens=8, total_tokens=20
        )
        sse_lines = [f"data: {json.dumps(chunk1_data)}", "", f"data: {json.dumps(chunk2_data)}", ""]

        async def aiter_lines():
            for line in sse_lines:
                yield line

        mock_stream_resp = MagicMock()
        mock_stream_resp.status_code = 200
        mock_stream_resp.aiter_lines = aiter_lines
        mock_stream_resp.__aenter__ = AsyncMock(return_value=mock_stream_resp)
        mock_stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            chunks = [c async for c in client.astream_chat(sample_messages)]

        reasons = [c.finish_reason for c in chunks if c.finish_reason]
        assert reasons == ["MAX_TOKENS"]
        assert canonical_finish_reason(reasons[-1]) == "length"
        # Usage rides on the same final chunk, so the truncated call still bills,
        # and the chunks' usage adds up to the call's totals, counted once.
        assert chunks[-1].usage is not None
        billed = [c.usage for c in chunks if c.usage]
        assert sum(u.prompt_tokens for u in billed) == 12
        assert sum(u.completion_tokens for u in billed) == 8

    @pytest.mark.asyncio
    async def test_system_message_handling(self, client):
        """Test system message handling in Gemini format."""
        messages = [
            Message.system("You are a helpful assistant specializing in math."),
            Message.user("What is 5 + 7?"),
        ]

        converted = await client._convert_messages_to_gemini_format(messages)
        assert len(converted) == 1  # Only user message, system is extracted separately
        assert isinstance(converted, list)

        # Verify system instruction extraction
        sys_instr = client._extract_system_instruction(messages)
        assert sys_instr == "You are a helpful assistant specializing in math."

    @pytest.mark.asyncio
    async def test_error_handling(self, client, sample_messages):
        """Test error handling in chat completion."""
        from miiflow_agent.core.exceptions import ProviderError

        mock_resp = _mock_httpx_response({}, status_code=400)
        mock_resp.text = "Bad request"

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            with pytest.raises(ProviderError):
                await client.achat(sample_messages)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status_code,body",
        [
            (401, "The bound service account is deleted or disabled."),
            (403, "PERMISSION_DENIED"),
            (400, '{"error": {"details": [{"reason": "API_KEY_INVALID"}]}}'),
        ],
    )
    async def test_rejected_credential_raises_authentication_error(
        self, client, sample_messages, status_code, body
    ):
        """A rejected key fails every call alike; it must be distinguishable
        from a per-request ProviderError so loops can stop on it."""
        from miiflow_agent.core.exceptions import AuthenticationError

        mock_resp = _mock_httpx_response({}, status_code=status_code)
        mock_resp.text = body

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            with pytest.raises(AuthenticationError):
                await client.achat(sample_messages)

    @pytest.mark.asyncio
    async def test_stream_error_handling(self, client, sample_messages):
        """Test error handling in streaming."""
        from miiflow_agent.core.exceptions import ProviderError

        mock_stream_resp = MagicMock()
        mock_stream_resp.status_code = 500
        mock_stream_resp.aread = AsyncMock(return_value=b"Internal Server Error")
        mock_stream_resp.__aenter__ = AsyncMock(return_value=mock_stream_resp)
        mock_stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=mock_stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            with pytest.raises(ProviderError):
                async for _ in client.astream_chat(sample_messages):
                    pass

    @pytest.mark.asyncio
    async def test_gemini_models(self):
        """Test Gemini model variations."""
        from miiflow_agent.providers.gemini_client import GeminiClient

        models = [
            "gemini-3.8-flash",
            "gemini-3.1-pro",
            "gemini-3.1-flash-lite",
        ]

        for model in models:
            test_client = GeminiClient(model=model, api_key="test")
            assert test_client.model == model
            assert test_client.provider_name == "gemini"

    @pytest.mark.asyncio
    async def test_tool_name_sanitization_round_trip(self, client, sample_messages):
        """Test that sanitized tool names are mapped back to originals."""
        rest_data = _make_rest_response(
            function_calls=[{"name": "my_special_tool", "args": {"x": 1}}]
        )

        mock_resp = _mock_httpx_response(rest_data)

        async def mock_post(url, json=None, headers=None):
            return mock_resp

        mock_http = AsyncMock()
        mock_http.post = mock_post
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        tools = [
            {
                "name": "my/special/tool",  # Has chars that need sanitizing
                "description": "A tool",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
            }
        ]

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            response = await client.achat(sample_messages, tools=tools)

        tc = response.message.tool_calls[0]
        # The original name should be restored
        assert tc["function"]["name"] == "my/special/tool"
        # The gemini name should be in metadata
        assert tc["function_call_metadata"]["gemini_function_name"] == "my_special_tool"

    @pytest.mark.asyncio
    async def test_convert_to_rest_format(self):
        """Test the _convert_to_rest_format helper."""
        from miiflow_agent.providers.gemini_client import _convert_to_rest_format

        messages = [
            {
                "role": "model",
                "parts": [
                    {
                        "function_call": {
                            "name": "search",
                            "args": {"q": "test"},
                            "thought_signature": "sig123",
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "function_response": {
                            "name": "search",
                            "response": {"result": "found it"},
                        }
                    }
                ],
            },
        ]

        rest = _convert_to_rest_format(messages)

        # Verify camelCase conversion
        assert "functionCall" in rest[0]["parts"][0]
        # thoughtSignature is a sibling of functionCall, not nested inside it
        assert rest[0]["parts"][0]["thoughtSignature"] == "sig123"
        assert "thoughtSignature" not in rest[0]["parts"][0]["functionCall"]

        assert "functionResponse" in rest[1]["parts"][0]
        assert rest[1]["parts"][0]["functionResponse"]["name"] == "search"

    @pytest.mark.asyncio
    async def test_parse_rest_response_with_thought_signature(self):
        """Test _parse_rest_response extracts thoughtSignature from part sibling."""
        from miiflow_agent.providers.gemini_client import _parse_rest_response

        # thoughtSignature is a sibling of functionCall in the part, not nested inside
        data = _make_rest_response(
            function_calls=[
                {
                    "name": "tool_a",
                    "args": {"param": "val"},
                    "thoughtSignature": "mysig",
                }
            ]
        )

        # Verify the test data structure is correct (sibling, not nested)
        part = data["candidates"][0]["content"]["parts"][0]
        assert "thoughtSignature" in part
        assert "thoughtSignature" not in part["functionCall"]

        content, tool_calls, usage, finish_reason = _parse_rest_response(data, {})

        assert content == ""
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "tool_a"
        assert tool_calls[0]["function_call_metadata"]["thought_signature"] == "mysig"
        assert finish_reason == "STOP"

    @pytest.mark.asyncio
    async def test_rest_url_building(self, client):
        """Test REST API URL construction."""
        url = client._build_rest_url(streaming=False)
        assert "generateContent" in url
        assert "gemini-3.8-flash" in url

        url_stream = client._build_rest_url(streaming=True)
        assert "streamGenerateContent" in url_stream
        assert "alt=sse" in url_stream

    @pytest.mark.asyncio
    async def test_api_key_travels_in_a_header_not_the_url(self, client):
        """A key in the query string is echoed by every httpx INFO log line,
        traceback, and proxy access log — that is how platform credentials end
        up in log aggregators."""
        assert "test-key" not in client._build_rest_url(streaming=False)
        assert "test-key" not in client._build_rest_url(streaming=True)
        assert client._auth_headers() == {"x-goog-api-key": "test-key"}

    @pytest.mark.asyncio
    async def test_rest_url_strips_models_prefix(self):
        """Test that models/ prefix in model name is stripped to avoid double prefix."""
        from miiflow_agent.providers.gemini_client import GeminiClient

        client = GeminiClient(model="models/gemini-3.8-flash", api_key="test-key")
        url = client._build_rest_url(streaming=False)
        # Should have /models/gemini-3.8-flash NOT /models/models/gemini-3.8-flash
        assert "/models/gemini-3.8-flash:" in url
        assert "/models/models/" not in url


# --- effort -> thinkingLevel -------------------------------------------------


def _capture_post_body(client, messages, **kwargs):
    """Run a non-streaming call and return the JSON body it POSTed."""
    import asyncio

    sent = {}

    async def mock_post(url, json=None, headers=None):
        sent["body"] = json
        return _mock_httpx_response(_make_rest_response(text="ok"))

    mock_http = AsyncMock()
    mock_http.post = mock_post
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=False)
    with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
        asyncio.run(client.achat(messages, **kwargs))
    return sent["body"]


def _gemini(**kwargs):
    from miiflow_agent.providers.gemini_client import GeminiClient

    return GeminiClient(api_key="test-key", **kwargs)


from miiflow_agent.models.effort import warn_effort_not_sent as _warn_effort_not_sent  # noqa: E402


class TestGeminiEffort:
    """`effort` from an assistant's model_config (a constructor kwarg, as on
    AnthropicClient and OpenAIClient) becomes `thinkingConfig.thinkingLevel`."""

    def test_configured_effort_is_sent_as_thinking_level(self, sample_messages):
        body = _capture_post_body(
            _gemini(model="gemini-3.1-pro-preview", effort="low"), sample_messages
        )
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}

    def test_no_effort_sends_no_thinking_config(self, sample_messages):
        body = _capture_post_body(_gemini(model="gemini-3.1-pro-preview"), sample_messages)
        assert "thinkingConfig" not in body["generationConfig"]

    def test_thinking_level_rides_alongside_a_json_schema(self, sample_messages):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        body = _capture_post_body(
            _gemini(model="gemini-3.1-pro-preview", effort="medium"),
            sample_messages,
            json_schema=schema,
        )
        config = body["generationConfig"]
        assert config["thinkingConfig"] == {"thinkingLevel": "medium"}
        assert config["responseMimeType"] == "application/json"

    @pytest.mark.parametrize(
        "model, effort",
        [
            ("gemini-4-argon", "xhigh"),  # only Hydrogen takes xhigh
            ("gemini-3.1-pro", "max"),  # a Claude level left by a model swap
            ("gemini-9-unknown", "low"),  # uncatalogued: scale unknown
        ],
    )
    def test_a_level_above_the_scale_is_dropped_with_a_warning(
        self, sample_messages, caplog, model, effort
    ):
        _warn_effort_not_sent.cache_clear()
        with caplog.at_level("WARNING", logger="miiflow_agent.models.effort"):
            client = _gemini(model=model, effort=effort)
        body = _capture_post_body(client, sample_messages)
        assert "thinkingConfig" not in body["generationConfig"]
        assert f"effort={effort!r}" in caplog.text

    @pytest.mark.parametrize(
        "model, effort, sent",
        [
            # Dropping these would run 3.1 Pro at its default, `high`: the
            # opposite of what was asked. The lowest level is the nearest.
            ("gemini-3.1-pro-preview", "minimal", "low"),
            ("gemini-3.1-pro-preview", "none", "low"),
            ("gemini-3.1-flash-lite", "none", "minimal"),
        ],
    )
    def test_a_level_below_the_scale_is_sent_as_the_lowest(
        self, sample_messages, model, effort, sent
    ):
        body = _capture_post_body(_gemini(model=model, effort=effort), sample_messages)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": sent}

    def test_a_dropped_effort_warns_once_per_model_and_level(self, caplog):
        _warn_effort_not_sent.cache_clear()
        with caplog.at_level("WARNING", logger="miiflow_agent.models.effort"):
            for _ in range(3):
                _gemini(model="gemini-3.1-pro", effort="max")
        assert caplog.text.count("effort='max'") == 1

    def test_thinking_disabled_sends_the_lowest_level_over_the_configured_one(
        self, sample_messages
    ):
        client = _gemini(model="gemini-3.1-pro-preview", effort="high")
        body = _capture_post_body(client, sample_messages, thinking_disabled=True)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
        # The next call without it is back at the configured level.
        body = _capture_post_body(client, sample_messages)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}

    def test_thinking_disabled_reaches_gemini_through_llm_client(self, sample_messages):
        # LLMClient strips control kwargs a provider does not handle; Gemini
        # now handles this one, so it must survive the strip.
        from miiflow_agent.core.client import LLMClient

        kwargs = {"thinking_disabled": True}
        LLMClient(_gemini(model="gemini-3.1-pro"))._strip_control_kwargs(kwargs)
        assert kwargs == {"thinking_disabled": True}

    def test_an_unknown_stored_effort_is_dropped_not_refused(self, sample_messages, caplog):
        # Before GeminiClient sent a level, any stored value was ignored, and
        # the server does not validate it on write. Refusing one would make an
        # assistant that worked yesterday fail every turn.
        _warn_effort_not_sent.cache_clear()
        with caplog.at_level("WARNING", logger="miiflow_agent.models.effort"):
            client = _gemini(model="gemini-3.1-pro", effort="auto")
        body = _capture_post_body(client, sample_messages)
        assert "thinkingConfig" not in body["generationConfig"]
        assert "no provider knows that level" in caplog.text

    def test_a_stored_effort_is_normalised(self, sample_messages):
        body = _capture_post_body(_gemini(model="gemini-3.1-pro", effort=" Medium "), sample_messages)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "medium"}

    def test_effort_overrides_call_is_accepted_and_not_forwarded(self, sample_messages):
        client = _gemini(model="gemini-4-hydrogen", effort="xhigh", effort_overrides_call=True)
        body = _capture_post_body(client, sample_messages)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "xhigh"}

    @pytest.mark.asyncio
    async def test_streaming_sends_the_same_thinking_level(self, sample_messages):
        client = _gemini(model="gemini-3.1-pro-preview", effort="low")
        sse = f"data: {json.dumps(_make_rest_response(text='ok', finish_reason='STOP'))}"

        async def aiter_lines():
            yield sse

        stream_resp = MagicMock()
        stream_resp.status_code = 200
        stream_resp.aiter_lines = aiter_lines
        stream_resp.__aenter__ = AsyncMock(return_value=stream_resp)
        stream_resp.__aexit__ = AsyncMock(return_value=False)
        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("miiflow_agent.providers.gemini_client.httpx.AsyncClient", return_value=mock_http):
            [c async for c in client.astream_chat(sample_messages)]

        body = mock_http.stream.call_args.kwargs["json"]
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


class TestGeminiNativePdfBlocks:
    """Gemini receives PDFs <= 20 MiB as native inlineData (application/pdf)
    so scanned/image-only pages are visually readable, matching Claude/OpenAI."""

    @pytest.mark.asyncio
    async def test_inline_pdf_document_block_sends_native_inline_data(self):
        import base64
        from miiflow_agent.core.message import DocumentBlock, Message, MessageRole, TextBlock
        from miiflow_agent.providers.gemini_client import _convert_to_rest_format

        pdf_bytes = b"%PDF-1.4\n1 0 obj <<>> endobj\ntrailer <<>>\n%%EOF"
        b64 = base64.b64encode(pdf_bytes).decode("ascii")
        doc = DocumentBlock(
            document_url=f"data:application/pdf;base64,{b64}",
            document_type="pdf",
            filename="施工合同.pdf",
            metadata={"file_size": len(pdf_bytes)},
        )
        msg = Message(
            role=MessageRole.USER,
            content=[TextBlock(text="Check payment clauses"), doc],
        )

        client = _gemini(model="models/gemini-4-neon")
        with patch("miiflow_agent.providers.gemini_client.document_to_text") as mock_text:
            converted = await client._convert_messages_to_gemini_format([msg])

        mock_text.assert_not_called()
        rest = _convert_to_rest_format(converted)
        parts = rest[0]["parts"]
        inline_parts = [p for p in parts if "inlineData" in p]
        text_parts = [p["text"] for p in parts if "text" in p]
        assert inline_parts == [
            {"inlineData": {"mimeType": "application/pdf", "data": b64}}
        ]
        assert "Check payment clauses" in text_parts
        assert "[Attached PDF: 施工合同.pdf]" in text_parts

    @pytest.mark.asyncio
    async def test_oversize_pdf_falls_back_to_text_extraction(self):
        import base64
        from miiflow_agent.core.message import DocumentBlock, Message, MessageRole

        pdf_bytes = b"%PDF-1.4\noversize"
        b64 = base64.b64encode(pdf_bytes).decode("ascii")
        doc = DocumentBlock(
            document_url=f"data:application/pdf;base64,{b64}",
            document_type="pdf",
            filename="huge.pdf",
            metadata={"file_size": 25 * 1024 * 1024},
        )
        client = _gemini(model="models/gemini-4-neon")
        with patch(
            "miiflow_agent.providers.gemini_client.document_to_text",
            return_value="[PDF Document [huge.pdf]]\n\nExtracted text",
        ) as mock_text:
            converted = await client._convert_messages_to_gemini_format(
                [Message(role=MessageRole.USER, content=[doc])]
            )

        mock_text.assert_called_once()
        assert converted[0]["parts"] == [{"text": "[PDF Document [huge.pdf]]\n\nExtracted text"}]

    @pytest.mark.asyncio
    async def test_hosted_pdf_url_within_cap_sends_inline_data(self):
        import base64
        from miiflow_agent.core.message import DocumentBlock, Message, MessageRole

        pdf_bytes = b"%PDF-1.7\nhosted-scanned-pdf"
        b64 = base64.b64encode(pdf_bytes).decode("ascii")

        async def aiter_bytes(chunk_size=16384):
            yield pdf_bytes

        stream_resp = MagicMock()
        stream_resp.headers = {"content-length": str(len(pdf_bytes))}
        stream_resp.raise_for_status = MagicMock()
        stream_resp.aiter_bytes = aiter_bytes
        stream_resp.__aenter__ = AsyncMock(return_value=stream_resp)
        stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        doc = DocumentBlock(
            document_url="https://files.example.com/scan.pdf",
            document_type="pdf",
            filename="scan.pdf",
        )
        client = _gemini(model="models/gemini-4-neon")
        with (
            patch(
                "miiflow_agent.providers.gemini_client.validate_external_url",
                return_value=(True, ""),
            ),
            patch(
                "miiflow_agent.providers.gemini_client.public_async_http_client",
                return_value=mock_http,
            ),
        ):
            converted = await client._convert_messages_to_gemini_format(
                [Message(role=MessageRole.USER, content=[doc])]
            )

        assert converted[0]["parts"] == [
            {"inline_data": {"mime_type": "application/pdf", "data": b64}},
            {"text": "[Attached PDF: scan.pdf]"},
        ]

    @pytest.mark.asyncio
    async def test_tool_result_with_pdf_document_block_includes_inline_data(self):
        import base64
        from miiflow_agent.core.message import DocumentBlock, Message, MessageRole, TextBlock

        pdf_bytes = b"%PDF-1.4\ntool-pdf"
        b64 = base64.b64encode(pdf_bytes).decode("ascii")
        tool_msg = Message(
            role=MessageRole.TOOL,
            name="fetch_doc",
            tool_call_id="call_1",
            content=[
                TextBlock(text="Loaded contract"),
                DocumentBlock(
                    document_url=f"data:application/pdf;base64,{b64}",
                    document_type="pdf",
                    filename="contract.pdf",
                ),
            ],
        )
        client = _gemini(model="models/gemini-4-neon")
        converted = await client._convert_messages_to_gemini_format([tool_msg])
        parts = converted[0]["parts"]
        assert parts[0]["function_response"]["name"] == "fetch_doc"
        assert "Loaded contract" in parts[0]["function_response"]["response"]["result"]
        assert "[Attached PDF: contract.pdf]" in parts[0]["function_response"]["response"]["result"]
        assert parts[1] == {"inline_data": {"mime_type": "application/pdf", "data": b64}}

    @pytest.mark.asyncio
    async def test_application_pdf_document_type_and_unsafe_redirect_handling(self):
        from miiflow_agent.core.message import DocumentBlock, Message, MessageRole

        async def aiter_bytes(chunk_size=16384):
            yield b"%PDF-1.7\nshould-not-deliver"

        stream_resp = MagicMock()
        stream_resp.url = "http://127.0.0.1/internal.pdf"
        stream_resp.headers = {}
        stream_resp.raise_for_status = MagicMock()
        stream_resp.aiter_bytes = aiter_bytes
        stream_resp.__aenter__ = AsyncMock(return_value=stream_resp)
        stream_resp.__aexit__ = AsyncMock(return_value=False)

        mock_http = AsyncMock()
        mock_http.stream = MagicMock(return_value=stream_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        doc = DocumentBlock(
            document_url="https://files.example.com/redirect.pdf",
            document_type="application/pdf",
            filename="redirect.pdf",
        )
        client = _gemini(model="models/gemini-4-neon")
        with patch(
            "miiflow_agent.providers.gemini_client.public_async_http_client",
            return_value=mock_http,
        ):
            converted = await client._convert_messages_to_gemini_format(
                [Message(role=MessageRole.USER, content=[doc])]
            )

        assert len(converted[0]["parts"]) == 1
        assert "Redirect URL security check failed" in converted[0]["parts"][0]["text"]


class TestCacheWriteOptOut:
    """`cache_writes=False` sends `cacheControl`, but only where writes are billed."""

    @pytest.fixture
    def messages(self):
        return [Message(role=MessageRole.USER, content="Hello")]

    @pytest.mark.parametrize(
        "model", ["gemini-4-hydrogen", "models/gemini-4-neon", "gemini-4-carbon", "gemini-helium"]
    )
    def test_opting_out_turns_cache_writes_off(self, messages, model):
        body = _capture_post_body(_gemini(model=model), messages, cache_writes=False)
        # Top level of the request, not inside generationConfig.
        assert body["cacheControl"] == {"mode": "OFF"}
        assert "cacheControl" not in body["generationConfig"]

    def test_caching_stays_on_by_default(self, messages):
        # Agent loops resend their prefix, and one 0.05x read repays the write.
        client = _gemini(model="gemini-4-neon")
        assert "cacheControl" not in _capture_post_body(client, messages)
        assert "cacheControl" not in _capture_post_body(client, messages, cache_writes=True)

    @pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-3.1-pro", "not-in-catalog"])
    def test_models_with_free_writes_are_not_sent_the_field(self, messages, model):
        body = _capture_post_body(_gemini(model=model), messages, cache_writes=False)
        assert "cacheControl" not in body

    @pytest.mark.asyncio
    async def test_streaming_sends_the_same_opt_out(self, messages):
        client = _gemini(model="gemini-4-neon")
        with patch.object(
            client, "_build_rest_request_body", wraps=client._build_rest_request_body
        ) as build, patch("httpx.AsyncClient", side_effect=RuntimeError("stop before the network")):
            with pytest.raises(Exception, match="stop before the network"):
                async for _ in client.astream_chat(messages, cache_writes=False):
                    pass
        assert build.call_args.kwargs["cache_control"] == {"mode": "OFF"}

    @pytest.mark.asyncio
    async def test_the_opt_out_reaches_the_wire_through_llm_client(self):
        from miiflow_agent.core.client import LLMClient

        http = AsyncMock()
        http.__aenter__.return_value = http
        http.post.return_value = _mock_httpx_response(_make_rest_response(text="ok"))
        with patch("httpx.AsyncClient", return_value=http):
            await LLMClient(_gemini(model="gemini-4-hydrogen")).achat(
                [{"role": "user", "content": "Hello"}], cache_writes=False
            )
        assert http.post.call_args.kwargs["json"]["cacheControl"] == {"mode": "OFF"}

    def test_llm_client_passes_it_to_gemini_only(self):
        from miiflow_agent.core.client import LLMClient

        kwargs = {"cache_writes": False}
        LLMClient(_gemini(model="gemini-4-neon"))._strip_control_kwargs(kwargs)
        assert kwargs == {"cache_writes": False}

        for provider in ("openai", "anthropic", "mistral"):
            other = MagicMock()
            other.provider_name = provider
            kwargs = {"cache_writes": False}
            LLMClient(other)._strip_control_kwargs(kwargs)
            assert kwargs == {}, provider
