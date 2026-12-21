"""Amazon Bedrock provider implementation using Anthropic's Bedrock client."""

from typing import Optional

from anthropic import AsyncAnthropicBedrock

from ..models.anthropic import supports_structured_outputs
from .anthropic_client import AnthropicClient

# Claude models Bedrock serves through its Messages-API endpoint (Opus 4.7 and
# later). That endpoint does not offer structured outputs, unlike the legacy
# ARN-versioned integration that serves Opus 4.6 and earlier. Spelled as API
# identifiers so a match works against any Bedrock ID shape.
# Matched by SUBSTRING against the Bedrock model id, so each entry also covers
# the newer point releases of its line ("claude-opus-5" covers
# "claude-opus-5-5", "claude-sonnet-5" covers "claude-sonnet-5-5"). The Haiku
# entry cannot be written that way: "claude-haiku-5" must not capture
# "claude-haiku-4-5", and more importantly the two Haikus sit on OPPOSITE sides
# of this gate — Bedrock serves Haiku 5.5 on the Messages-API endpoint (no
# structured outputs) and Haiku 4.5 on the legacy ARN-versioned one (structured
# outputs supported) — so it is spelled out in full.
_NO_STRUCTURED_OUTPUTS_ON_BEDROCK = (
    "claude-fable-5",
    "claude-mythos",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-haiku-5-5",
)


class BedrockClient(AnthropicClient):
    """
    Amazon Bedrock provider client for Claude models.

    Leverages Anthropic's built-in Bedrock support, which provides the same
    .messages.create() and .messages.stream() API as the regular Anthropic client.
    This means we can reuse all message conversion, tool calling, and streaming
    logic from AnthropicClient, including native structured outputs support.
    """

    def __init__(
        self,
        model: str,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        region_name: str,
        aws_session_token: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Bedrock client with AWS credentials.

        Args:
            model: Bedrock model ID. The shape depends on which Bedrock
                   integration serves the model: Opus 4.6 and earlier need a
                   cross-region inference profile ID (region prefix, e.g.
                   "us.anthropic.claude-sonnet-4-6") because on-demand
                   throughput is refused on their base IDs, while Opus 4.7 and
                   later are served by the Messages-API endpoint and take the
                   plain provider-prefixed ID ("anthropic.claude-opus-5"),
                   which has no inference profile to name.
            aws_access_key_id: AWS Access Key ID
            aws_secret_access_key: AWS Secret Access Key
            region_name: AWS region (e.g., "us-east-1", "us-west-2")
            aws_session_token: Optional AWS session token for temporary credentials
            **kwargs: Additional arguments passed to AnthropicClient (``effort``,
                ``cache_ttl``, ``conversation_cache_ttl``) and ModelClient
        """
        # AnthropicClient.__init__ runs in full: it sets the request settings
        # (effort, cache TTLs, the tool-name map) that achat and astream_chat
        # read. Skipping it left a Bedrock client without them, so every
        # request failed with AttributeError. Only the SDK client differs,
        # through _create_sdk_client.
        self._bedrock_client_args = {
            "aws_access_key": aws_access_key_id,
            "aws_secret_key": aws_secret_access_key,
            "aws_region": region_name,
            "aws_session_token": aws_session_token,
        }
        super().__init__(model=model, api_key=None, **kwargs)
        self.provider_name = "bedrock"

    def _create_sdk_client(self, api_key: Optional[str]) -> AsyncAnthropicBedrock:
        # The credentials are kept only until the SDK client holds them.
        client_args, self._bedrock_client_args = self._bedrock_client_args, None
        if client_args is None:
            raise RuntimeError("BedrockClient builds its SDK client once, in __init__")
        return AsyncAnthropicBedrock(**client_args)

    def _supports_structured_outputs(self) -> bool:
        """
        Check if the current Bedrock model supports native structured outputs.

        Support here is a property of the PLATFORM as well as the model, so the
        first-party answer is not reusable on its own. Bedrock's legacy
        ARN-versioned integration (Opus 4.6 and earlier: Opus 4.6, Sonnet 4.6,
        Sonnet 4.5, Opus 4.5, Haiku 4.5) supports structured outputs; the newer
        Messages-API endpoint that serves Opus 4.7 and later — Fable 5, Opus 5,
        Opus 5.5, Opus 4.8, Opus 4.7, Sonnet 5, Sonnet 5.5, Haiku 5.5 — does
        not, and a request carrying the format is rejected there even though the
        same model accepts it on the Claude API. So a model must clear BOTH
        gates. Note that the Haiku line now straddles the split: Haiku 4.5
        passes this gate and its successor Haiku 5.5 does not, so an upgrade
        within the tier silently loses strict schemas on Bedrock (not on the
        Claude API, where Haiku 5.5 supports them).

        Bedrock model IDs are matched by substring because they carry a
        provider prefix and, on the legacy path, a regional inference-profile
        prefix and version suffix ("us.anthropic.claude-sonnet-4-6").
        """
        model_lower = (self.model or "").lower()
        if any(name in model_lower for name in _NO_STRUCTURED_OUTPUTS_ON_BEDROCK):
            return False
        return supports_structured_outputs(self.model)

    def _supports_native_mcp(self) -> bool:
        """
        Check if Bedrock supports native MCP.

        Native MCP (the mcp-client beta) is an Anthropic API-specific feature
        that allows server-side MCP execution. This feature is NOT supported by
        Amazon Bedrock - attempting to use it results in:
        "extraneous key [mcp_servers] is not permitted"

        Returns:
            False - Bedrock does not support native MCP
        """
        return False

    # All other methods (achat, astream_chat, convert_schema_to_provider_format,
    # convert_message_to_provider_format, _prepare_messages, etc.) are inherited
    # from AnthropicClient and work as-is since Bedrock uses the same API!
