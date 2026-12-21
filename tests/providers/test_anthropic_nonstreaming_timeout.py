"""A non-streaming Claude request reaches the wire whatever its max_tokens.

The Anthropic SDK refuses a non-streaming ``messages.create`` whose
``max_tokens`` could take longer than ten minutes to generate (above about
21,333 tokens), raising "Streaming is required for operations that may take
longer than 10 minutes", unless the request names a timeout. ``achat``
defaults ``max_tokens`` to ``DEFAULT_MAX_TOKENS`` (32,768) and bounds the call
with its own ``self.timeout``, so every request it sends must carry that
timeout. Without it, every one-shot call to a Claude model that did not pass
a small ``max_tokens`` failed before leaving the process.

These tests run the real SDK ``create`` over a mocked HTTP transport.
Patching ``messages.create``, as most provider tests do, skips the SDK guard,
which is how the refusal went unnoticed.
"""

import json
from typing import Callable, List

import anthropic
import httpx
import pytest

from miiflow_agent.core import Message
from miiflow_agent.providers.anthropic_client import DEFAULT_MAX_TOKENS, AnthropicClient
from miiflow_agent.providers.bedrock_client import BedrockClient

MODEL = "claude-sonnet-5-5"
SDK_CONNECT_TIMEOUT = anthropic.DEFAULT_TIMEOUT.connect


@pytest.fixture
async def mock_transport():
    """``(http_client, seen)``: an httpx client answering every request with a
    one-block Claude message, and the requests it received. Closed after the
    test."""
    seen: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{"type": "text", "text": '{"ok": true}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    yield http_client, seen
    await http_client.aclose()


def _anthropic(timeout: float, http_client: httpx.AsyncClient) -> AnthropicClient:
    client = AnthropicClient(model=MODEL, api_key="test-key", timeout=timeout)
    client.client = anthropic.AsyncAnthropic(
        api_key="test-key", max_retries=0, http_client=http_client
    )
    return client


def _bedrock(timeout: float, http_client: httpx.AsyncClient) -> BedrockClient:
    client = BedrockClient(
        model="anthropic.claude-sonnet-5-5",
        aws_access_key_id="test-key-id",
        aws_secret_access_key="test-secret",
        region_name="us-east-1",
        timeout=timeout,
    )
    client.client = anthropic.AsyncAnthropicBedrock(
        aws_access_key="test-key-id",
        aws_secret_key="test-secret",
        aws_region="us-east-1",
        max_retries=0,
        http_client=http_client,
    )
    return client


def _sent(request: httpx.Request) -> dict:
    return json.loads(request.content)


def _assert_timeout(request: httpx.Request, bound: float) -> None:
    timeout = request.extensions["timeout"]
    assert timeout["read"] == bound
    assert timeout["connect"] == min(bound, SDK_CONNECT_TIMEOUT)


def test_the_sdk_refuses_the_default_max_tokens_without_a_timeout():
    """The case these tests guard, read from the SDK itself: if it stops
    refusing, the guard below is no longer needed."""
    sdk = anthropic.AsyncAnthropic(api_key="test-key")
    with pytest.raises(ValueError, match="Streaming is required"):
        sdk._calculate_nonstreaming_timeout(DEFAULT_MAX_TOKENS, None)


@pytest.mark.parametrize("build", [_anthropic, _bedrock], ids=["anthropic", "bedrock"])
async def test_default_max_tokens_reaches_the_wire_with_the_client_timeout(
    build: Callable, mock_transport
):
    http_client, seen = mock_transport
    client = build(123.0, http_client)

    response = await client.achat([Message.user("Reply OK.")])

    assert response.message.content == '{"ok": true}'
    assert len(seen) == 1
    assert _sent(seen[0])["max_tokens"] == DEFAULT_MAX_TOKENS
    _assert_timeout(seen[0], 123.0)


async def test_structured_output_request_reaches_the_wire_with_the_client_timeout(
    mock_transport,
):
    """The beta client (native structured outputs, native MCP) has the same guard."""
    http_client, seen = mock_transport
    client = _anthropic(45.0, http_client)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}

    response = await client.achat([Message.user("Reply OK.")], json_schema=schema)

    assert response.message.content == '{"ok": true}'
    assert len(seen) == 1
    assert seen[0].url.params.get("beta") == "true"
    assert _sent(seen[0])["max_tokens"] == DEFAULT_MAX_TOKENS
    _assert_timeout(seen[0], 45.0)


async def test_explicit_max_tokens_above_the_ceiling_reaches_the_wire(mock_transport):
    http_client, seen = mock_transport
    client = _anthropic(300.0, http_client)

    await client.achat([Message.user("Reply OK.")], max_tokens=64_000)

    assert len(seen) == 1
    assert _sent(seen[0])["max_tokens"] == 64_000
    _assert_timeout(seen[0], 300.0)


async def test_a_bound_below_the_sdk_connect_timeout_caps_connect_too(mock_transport):
    http_client, seen = mock_transport
    client = _anthropic(2.0, http_client)

    await client.achat([Message.user("Reply OK.")])

    _assert_timeout(seen[0], 2.0)


async def test_bedrock_streaming_request_reaches_the_wire(mock_transport):
    """A Bedrock client carries the request settings AnthropicClient sets. It
    used to skip that constructor, so every request, streaming included,
    failed on the missing ``effort`` before it was sent."""
    http_client, seen = mock_transport
    client = _bedrock(60.0, http_client)

    # The mocked transport answers with a JSON body, not an AWS event stream,
    # so reading the stream fails; the request is what this test is about.
    with pytest.raises(Exception):
        await client.astream_chat([Message.user("Reply OK.")], max_tokens=100).__anext__()

    assert len(seen) == 1
    assert seen[0].url.path.endswith("/invoke-with-response-stream")
    assert client.provider_name == "bedrock"


def test_bedrock_takes_effort_and_cache_ttl_from_model_config():
    client = BedrockClient(
        model="anthropic.claude-sonnet-5-5",
        aws_access_key_id="test-key-id",
        aws_secret_access_key="test-secret",
        region_name="us-east-1",
        effort="high",
        cache_ttl="1h",
    )

    assert client.effort == "high"
    assert client.cache_ttl == "1h"
    assert isinstance(client.client, anthropic.AsyncAnthropicBedrock)
