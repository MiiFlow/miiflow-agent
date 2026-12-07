"""Tool registry for managing function, HTTP, and MCP tools."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

#: Rough average compiled JSON-schema size (bytes) of a single tool, measured
#: across this codebase's tool surface (median ~1.0 KB, mean ~1.8 KB). The
#: per-provider ToolSearch threshold is a COUNT, but the provider's grammar
#: compiler actually trips on combined SIZE — and a few param-heavy tools
#: (recommend_action ~22 KB, dispatch_assistant ~10 KB, google_ads_* ~4 KB) can
#: blow the limit at a low count. So the schema cap also bounds total size at
#: ``threshold * this``, which equals the count budget for typical tools but
#: clamps sooner when big schemas are present.
_TYPICAL_TOOL_SCHEMA_BYTES = 1500

from .exceptions import ToolPreparationError, is_tool_validation_error, log_tool_failure
from .function import FunctionTool
from .http import HTTPTool
from .schemas import ToolFailure, ToolResult, ToolSchema
from .types import ToolType

if TYPE_CHECKING:
    from .mcp import MCPTool, MCPToolManager, NativeMCPServerConfig

logger = logging.getLogger(__name__)


def _sanitize_tool_name(name: str) -> str:
    """Sanitize tool name to match provider patterns (e.g., OpenAI's ^[a-zA-Z0-9_-]+$)."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")
    return sanitized[:64]


class ToolRegistry:
    """Tool registry with allowlist validation and safe execution.

    Supports three types of tools:
    - FunctionTool: Python function wrappers
    - HTTPTool: REST API wrappers
    - MCPTool: Model Context Protocol server tools
    """

    def __init__(
        self,
        allowlist: Optional[List[str]] = None,
        enable_logging: bool = True,
        *,
        tool_search_enabled: bool = True,
        tool_search_threshold: Optional[int] = None,
        tool_bridge_enabled: bool = False,
    ):
        self.tools: Dict[str, FunctionTool] = {}
        self.http_tools: Dict[str, HTTPTool] = {}
        self.mcp_tools: Dict[str, MCPTool] = {}
        self.mcp_manager: Optional[MCPToolManager] = None
        self.allowlist = set(allowlist) if allowlist else None
        self.enable_logging = enable_logging
        self.execution_stats: Dict[str, Dict[str, Any]] = {}
        # Memoized _schema_size results; invalidated on any registration.
        self._schema_size_cache: Dict[str, int] = {}
        # Map sanitized names back to original names for provider compatibility
        self._sanitized_to_original: Dict[str, str] = {}
        # Native MCP servers (for provider-side execution)
        self._native_mcp_servers: List[NativeMCPServerConfig] = []
        # Connector servers registered LAZILY: prepared (auth resolved, tool
        # selection applied) but not yet on the wire. The provider attaches a
        # connector on every request that names it — connecting to the MCP
        # server and listing its tools before generating a token — and in
        # production that cost 5–7s of first-token latency on system-agent
        # turns of which 1 in 70 ever called a connector tool (Sept 2026).
        # A pending server is promoted by `activate_native_mcp_server`, which
        # the host exposes to the model as a one-line "attach X" stub tool.
        self._pending_native_mcp_servers: List[NativeMCPServerConfig] = []

        # ToolSearch: provider-agnostic deferred-tool discovery.
        from . import tool_search as _tool_search_mod

        self.tool_search_enabled = tool_search_enabled
        # Track whether the threshold was set explicitly by the caller so
        # ``calibrate_for_provider`` knows whether it can replace it with
        # the provider-safe default. Explicit overrides win and survive
        # binding to any provider.
        self._tool_search_threshold_explicit = tool_search_threshold is not None
        self.tool_search_threshold = (
            tool_search_threshold
            if tool_search_threshold is not None
            else _tool_search_mod.DEFAULT_TOOL_SEARCH_THRESHOLD
        )
        # Tools this registry keeps RESIDENT (never deferred / never hidden
        # behind tool search) on top of those whose schema declares
        # ``always_load``. Per-registry, not per-schema, on purpose: tool
        # objects are typically process-wide singletons shared by every run,
        # so flipping ``schema.metadata["always_load"]`` for one run would
        # leak into all of them. The host marks names here when it knows the
        # model is about to use them — e.g. the tools a skill activation just
        # surfaced — so they are not re-discovered through a (billed) search.
        self._always_load_overrides: set = set()
        # Cached lowercase searchable text per tool name (built lazily).
        self._search_index: Dict[str, str] = {}
        # The built-in tool_search FunctionTool, lazily built on first need.
        self._tool_search_tool: Optional[FunctionTool] = None

        # Bridge-model disclosure (tool_search / tool_describe / tool_call).
        # Strictly better than the in-process meta-tool on providers without
        # native deferral — discovered tools are invoked *through* the bridge
        # rather than appended to the tools array, so the array never grows
        # mid-run and the prompt cache survives (see ``tool_bridge``).
        #
        # Defaults OFF regardless, because switching it on materially changes
        # what the model sees: three tools plus the always-load core instead of
        # the full schema list. That is the host application's call to make per
        # environment, not a default this library should impose on every
        # existing caller at upgrade time.
        self.tool_bridge_enabled = tool_bridge_enabled
        self._bridge_tools: Optional[List[FunctionTool]] = None
        # Signature of the catalog the cached bridge was built from. The
        # bridge embeds the catalog in tool_search's description, so it must
        # be rebuilt when the registry's contents change — but NOT on every
        # call, or the description would be re-rendered (and potentially
        # re-ordered) each turn, defeating the caching it exists to protect.
        self._bridge_signature: Optional[tuple] = None

    def calibrate_for_provider(self, provider_name: Optional[str]) -> None:
        """Pin ``tool_search_threshold`` to the provider-safe ceiling unless
        the caller already passed an explicit override at construction.

        Each LLM provider compiles tool-use grammars differently — Anthropic
        materializes the full combined schema before issuing the call and
        trips on size around 13-15 mid-complexity tools; OpenAI and Gemini
        handle the same load fine. Adapters used to hard-code lower
        thresholds per assistant identity (Adlyse roots, specialists,
        suggester) to work around this; calling this method once at
        Agent.__init__ when the registry binds to a client makes that
        adapter-side tuning unnecessary.
        """
        if self._tool_search_threshold_explicit:
            return
        from . import tool_search as _tool_search_mod

        self.tool_search_threshold = _tool_search_mod.provider_safe_threshold(
            provider_name
        )

    def register(self, tool) -> None:
        """Register a function tool with allowlist validation."""
        if hasattr(tool, "_function_tool"):
            tool = tool._function_tool

        if not isinstance(tool, FunctionTool):
            raise TypeError(f"Expected FunctionTool or decorated function, got {type(tool)}")

        if hasattr(tool.schema, "name"):
            tool_name = tool.schema.name
        else:
            tool_name = tool.schema.get("name", tool.name)

        if self.allowlist and tool_name not in self.allowlist:
            raise ToolPreparationError(f"Tool '{tool_name}' not in allowlist: {self.allowlist}")

        self.tools[tool_name] = tool
        self._schema_size_cache.clear()
        self.execution_stats[tool_name] = {
            "calls": 0,
            "successes": 0,
            "failures": 0,
            "total_time": 0.0,
        }

        # Register sanitized name mapping for OpenAI compatibility
        sanitized_name = _sanitize_tool_name(tool_name)
        if sanitized_name != tool_name:
            self._sanitized_to_original[sanitized_name] = tool_name

        self._index_tool_for_search(
            tool_name,
            getattr(tool.definition, "description", "") or "",
            getattr(tool.definition, "metadata", {}) or {},
        )

        if self.enable_logging:
            logger.info(f"Registered function tool: {tool_name}")

    def register_http_tool(self, schema: ToolSchema) -> None:
        """Register an HTTP/REST API tool with schema."""
        if schema.tool_type != ToolType.HTTP_API:
            raise ValueError(f"Expected HTTP_API tool type, got {schema.tool_type}")

        if self.allowlist and schema.name not in self.allowlist:
            raise ToolPreparationError(
                f"HTTP tool '{schema.name}' not in allowlist: {self.allowlist}"
            )

        http_tool = HTTPTool(schema)
        self.http_tools[schema.name] = http_tool
        self._schema_size_cache.clear()
        self.execution_stats[schema.name] = {
            "calls": 0,
            "successes": 0,
            "failures": 0,
            "total_time": 0.0,
        }

        # Register sanitized name mapping for OpenAI compatibility
        sanitized_name = _sanitize_tool_name(schema.name)
        if sanitized_name != schema.name:
            self._sanitized_to_original[sanitized_name] = schema.name

        self._index_tool_for_search(schema.name, schema.description or "", schema.metadata or {})

        if self.enable_logging:
            logger.info(f"Registered HTTP tool: {schema.name} -> {schema.url}")

    def _index_tool_for_search(
        self,
        tool_name: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Cache the lowercase searchable text for a tool."""
        from . import tool_search as _tool_search_mod

        self._search_index[tool_name] = _tool_search_mod.build_searchable_text(
            tool_name, description or "", metadata or {}
        ).lower()

    def _resolve_name(self, name: str) -> str:
        """Resolve a potentially sanitized name back to the original name."""
        return self._sanitized_to_original.get(name, name)

    def get(self, name: str) -> Optional[FunctionTool]:
        """Get a function tool by name (supports sanitized names from OpenAI)."""
        resolved_name = self._resolve_name(name)
        return self.tools.get(resolved_name)

    def get_http_tool(self, name: str) -> Optional[HTTPTool]:
        """Get an HTTP tool by name (supports sanitized names from OpenAI)."""
        resolved_name = self._resolve_name(name)
        return self.http_tools.get(resolved_name)

    def register_mcp_tool(self, tool: MCPTool) -> None:
        """Register an MCP tool with allowlist validation.

        Args:
            tool: MCPTool instance to register

        Raises:
            ToolPreparationError: If tool not in allowlist
        """
        if self.allowlist and tool.name not in self.allowlist:
            raise ToolPreparationError(
                f"MCP tool '{tool.name}' not in allowlist: {self.allowlist}"
            )

        self.mcp_tools[tool.name] = tool
        self._schema_size_cache.clear()
        self.execution_stats[tool.name] = {
            "calls": 0,
            "successes": 0,
            "failures": 0,
            "total_time": 0.0,
        }

        # Register sanitized name mapping for OpenAI compatibility
        sanitized_name = _sanitize_tool_name(tool.name)
        if sanitized_name != tool.name:
            self._sanitized_to_original[sanitized_name] = tool.name

        self._index_tool_for_search(
            tool.name,
            getattr(tool, "description", "") or getattr(getattr(tool, "schema", None), "description", "") or "",
            getattr(getattr(tool, "schema", None), "metadata", {}) or {},
        )

        if self.enable_logging:
            logger.info(
                f"Registered MCP tool: {tool.name} "
                f"(server: {tool.server_name}, original: {tool.original_name})"
            )

    def register_mcp_manager(
        self,
        manager: MCPToolManager,
        allowed_names: Optional[set] = None,
    ) -> None:
        """Register tools from an MCPToolManager.

        Args:
            manager: Connected MCPToolManager with discovered tools
            allowed_names: Optional set of namespaced tool names
                (``"<server>__<tool>"``) to register. When a non-empty set is
                given, only matching tools are registered — the manager still
                holds the full discovery for reconnect/health, but the registry
                (and therefore the LLM's tool surface) sees only the user's
                selection. ``None`` **or an empty set** registers every
                discovered tool: an empty allowlist is treated as "no
                restriction" rather than "hide everything", so a caller that
                accidentally computes an empty selection can never silently
                black out MCP. Pass a non-empty set to actually restrict.
        """
        self.mcp_manager = manager
        registered = 0
        all_tools = manager.get_all_tools()
        for tool in all_tools:
            # `allowed_names` falsy (None or empty set) => register all.
            if allowed_names and tool.name not in allowed_names:
                continue
            self.register_mcp_tool(tool)
            registered += 1

        total = len(all_tools)
        if total and registered == 0:
            # The manager connected and discovered tools but none were
            # registered — they are connected-but-invisible to the LLM. This is
            # the classic "MCP stopped working" symptom; make it loud.
            logger.warning(
                f"register_mcp_manager: manager advertised {total} tool(s) but "
                f"registered 0 — MCP tools will be INVISIBLE to the LLM "
                f"(allowed_names={allowed_names!r})"
            )
        elif self.enable_logging:
            if allowed_names:
                logger.info(
                    f"Registered {registered}/{total} MCP tools from manager "
                    f"(filtered by selection)"
                )
            else:
                logger.info(f"Registered {registered} MCP tools from manager")

    def get_mcp_tool(self, name: str) -> Optional[MCPTool]:
        """Get an MCP tool by name (supports sanitized names from OpenAI).

        Args:
            name: Tool name (namespaced or sanitized)

        Returns:
            MCPTool instance or None if not found
        """
        resolved_name = self._resolve_name(name)
        return self.mcp_tools.get(resolved_name)

    def register_native_mcp_server(
        self, config: NativeMCPServerConfig, *, lazy: bool = False
    ) -> None:
        """Register an MCP server for native provider-side execution.

        Native MCP servers are handled directly by the LLM provider (Anthropic, OpenAI)
        rather than requiring client-side connection management.

        Args:
            config: NativeMCPServerConfig with server URL and auth details
            lazy: keep the server PENDING — known to the registry (so misrouted
                calls and diagnostics can name it) but absent from the wire
                until `activate_native_mcp_server(config.name)` promotes it.
        """
        if lazy:
            self._pending_native_mcp_servers.append(config)
            if self.enable_logging:
                logger.info(f"Registered native MCP server (pending): {config.name}")
            return
        self._native_mcp_servers.append(config)
        if self.enable_logging:
            logger.info(f"Registered native MCP server: {config.name} -> {config.url}")

    def get_pending_native_mcp_configs(self) -> List[NativeMCPServerConfig]:
        """Connector servers prepared for this run but not yet attached."""
        return self._pending_native_mcp_servers

    def activate_native_mcp_server(self, name: str) -> Optional[NativeMCPServerConfig]:
        """Promote a pending connector server onto the wire for the NEXT request.

        Returns the config when a pending server matched, the already-active
        config when it was attached earlier in the run (idempotent), and None
        when no server of that name is known. Tool schemas are rebuilt per
        step, so the request after the call carries the server and its
        toolset — one deliberate cache miss, paid only on turns that reach
        for the server.
        """
        for config in self._native_mcp_servers:
            if config.name == name:
                return config
        for index, config in enumerate(self._pending_native_mcp_servers):
            if config.name == name:
                self._pending_native_mcp_servers.pop(index)
                self._native_mcp_servers.append(config)
                if self.enable_logging:
                    logger.info(f"Activated native MCP server: {config.name}")
                return config
        return None

    def native_mcp_tool_count(self) -> int:
        """Tools the ATTACHED connector servers are known to serve.

        Counted toward the ToolSearch threshold (see `should_use_tool_search`):
        a connector's definitions land in the prompt exactly like local ones
        unless the run defers them, and deferral of an `mcp_toolset` is gated
        on tool search being active. A 3-local-tool assistant attached to a
        75-tool server used to ship every one of the 75 eagerly, ~280K prompt
        tokens per call, because only the 3 were counted.
        """
        total = 0
        for config in self._native_mcp_servers:
            known = config.known_tools or []
            disabled = set(config.disabled_tools or [])
            total += sum(1 for name in known if name not in disabled)
        return total

    def get_native_mcp_configs(self) -> List[NativeMCPServerConfig]:
        """Get all registered native MCP server configurations.

        Returns:
            List of NativeMCPServerConfig instances
        """
        return self._native_mcp_servers

    def native_mcp_server_for_tool(self, name: str) -> Optional[str]:
        """Name of the registered native MCP server that serves ``name``.

        Native-MCP tools are executed by the provider and are deliberately
        absent from this registry, so a call that reaches local dispatch under
        one of their names has been misrouted — it is not evidence the tool is
        unavailable. Returns None when no registered server claims the name.
        """
        for config in (*self._native_mcp_servers, *self._pending_native_mcp_servers):
            for source in (config.known_tools, config.allowed_tools):
                if source and name in source:
                    return config.name
        return None

    def has_native_mcp_servers(self) -> bool:
        """Check if any native MCP servers are registered.

        Returns:
            True if at least one native MCP server is registered
        """
        return len(self._native_mcp_servers) > 0

    def clear_native_mcp_servers(self) -> None:
        """Remove all registered native MCP servers (attached and pending)."""
        self._native_mcp_servers.clear()
        self._pending_native_mcp_servers.clear()
        if self.enable_logging:
            logger.info("Cleared all native MCP servers")

    def list_tools(self) -> List[str]:
        """List all registered tool names (function, HTTP, and MCP)."""
        return (
            list(self.tools.keys())
            + list(self.http_tools.keys())
            + list(self.mcp_tools.keys())
        )

    def get_schemas(self, provider: str, client=None) -> List[Dict[str, Any]]:
        """Get all tool schemas in provider format.

        Args:
            provider: Provider name (openai, anthropic, gemini, etc.)
            client: Optional client with convert_schema_to_provider_format method

        Returns:
            List of provider-formatted tool schemas
        """
        schemas = []

        # Function tools
        for tool in self.tools.values():
            if client and hasattr(client, "convert_schema_to_provider_format"):
                universal_schema = tool.definition.to_universal_schema()
                schemas.append(client.convert_schema_to_provider_format(universal_schema))
            else:
                schemas.append(tool.to_provider_format(provider))

        # HTTP tools
        for http_tool in self.http_tools.values():
            if client and hasattr(client, "convert_schema_to_provider_format"):
                universal_schema = http_tool.schema.to_universal_schema()
                schemas.append(client.convert_schema_to_provider_format(universal_schema))
            else:
                schemas.append(http_tool.schema.to_provider_format(provider))

        # MCP tools
        for mcp_tool in self.mcp_tools.values():
            if client and hasattr(client, "convert_schema_to_provider_format"):
                universal_schema = mcp_tool.schema.to_universal_schema()
                schemas.append(client.convert_schema_to_provider_format(universal_schema))
            else:
                schemas.append(mcp_tool.to_provider_format(provider))

        return schemas

    # ------------------------------------------------------------------
    # ToolSearch (provider-agnostic deferred-tool discovery)
    # ------------------------------------------------------------------

    def _iter_all_tool_entries(self):
        """Yield (name, description, metadata) for every registered tool."""
        for name, t in self.tools.items():
            md = getattr(getattr(t, "definition", None), "metadata", {}) or {}
            desc = getattr(getattr(t, "definition", None), "description", "") or ""
            yield name, desc, md
        for name, t in self.http_tools.items():
            md = getattr(getattr(t, "schema", None), "metadata", {}) or {}
            desc = getattr(getattr(t, "schema", None), "description", "") or ""
            yield name, desc, md
        for name, t in self.mcp_tools.items():
            md = getattr(getattr(t, "schema", None), "metadata", {}) or {}
            desc = getattr(t, "description", "") or getattr(getattr(t, "schema", None), "description", "") or ""
            yield name, desc, md

    def total_tool_count(self) -> int:
        """Number of registered tools across all kinds (excluding the meta-tool)."""
        return len(self.tools) + len(self.http_tools) + len(self.mcp_tools)

    def should_use_tool_search(self, threshold: Optional[int] = None) -> bool:
        """Whether ToolSearch should activate for the next LLM call.

        Activates when ``tool_search_enabled`` is True and the registered tool
        count exceeds ``threshold`` (or ``self.tool_search_threshold``).
        """
        if not self.tool_search_enabled:
            return False
        limit = threshold if threshold is not None else self.tool_search_threshold
        return self.total_tool_count() + self.native_mcp_tool_count() > limit

    def uses_tool_bridge(self, provider_name: Optional[str]) -> bool:
        """Whether a run on ``provider_name`` sends the bridge's tools array:
        ToolSearch on, not first-party Anthropic (which defers natively,
        ``defer_loading``), and the bridge enabled. That array is
        ``always_load + pinned + 3`` (``tool_bridge``). The one decision: the
        schema builder (``AgentToolExecutor``) and any host that must know
        which array a run sends read it here, so they cannot drift.
        """
        wants_search = self.should_use_tool_search()
        native_search = wants_search and provider_name == "anthropic"
        return bool(not native_search and wants_search and self.tool_bridge_enabled)

    def bridge_resident_names(self) -> set:
        """The names the bridge's array holds beside its three tools: the
        always-load core and the pinned continuation set. The one membership
        rule: the schema builder draws the array from it, and a host saying
        which tools are in the model's list reads it too."""
        from .tool_search import get_pinned_tool_names

        return set(self.get_always_load_names()) | set(get_pinned_tool_names())

    def mark_always_load(self, names: Iterable[str]) -> None:
        """Keep ``names`` resident for the life of this registry.

        A resident tool is sent without ``defer_loading`` on the native
        Anthropic path and stays in the always-visible core under the bridge
        and the in-process meta-tool, exactly like a tool whose schema
        declares ``always_load`` — but decided per registry (per run) rather
        than at tool definition. Names that are not (or not yet) registered
        are remembered and take effect once the tool is registered; nothing
        is ever emitted for a name with no tool behind it.

        Marking a tool that is already in the array flips it from deferred to
        loaded, which changes the tools prefix for the provider's cache — so
        mark at the same point the tool enters the registry (construction, or
        the mid-run registration it arrives in), never on a later iteration.
        """
        self._always_load_overrides.update(str(n) for n in names if n)

    def get_always_load_names(self) -> List[str]:
        """Names of tools flagged ``always_load`` in their schema metadata,
        plus those marked resident on this registry via ``mark_always_load``."""
        names: List[str] = []
        for name, _desc, md in self._iter_all_tool_entries():
            if md.get("always_load") or name in self._always_load_overrides:
                names.append(name)
        return names

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Lexically rank registered tools against ``query``.

        Returns up to ``max_results`` entries shaped as
        ``{"name", "description", "parameters"}`` (universal JSON schema).
        The built-in ``tool_search`` meta-tool is excluded from results.
        """
        from . import tool_search as _tool_search_mod

        query_tokens = _tool_search_mod._tokenize(query or "")
        if not query_tokens:
            return []

        scored: List[tuple] = []
        for name, _desc, _md in self._iter_all_tool_entries():
            if name == _tool_search_mod.TOOL_SEARCH_TOOL_NAME:
                continue
            text = self._search_index.get(name)
            if text is None:
                # Late-indexed tool (registered before this build); skip silently.
                continue
            score = _tool_search_mod.score_tool(query_tokens, text)
            if score > 0:
                scored.append((score, name))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: List[Dict[str, Any]] = []
        for _score, name in scored[:max_results]:
            schema = self._get_universal_schema(name)
            if schema is not None:
                results.append(schema)
        return results

    def _has_registered_tool(self, name: str) -> bool:
        """True if ``name`` is a registered function/http/mcp tool."""
        return name in self.tools or name in self.http_tools or name in self.mcp_tools

    def _schema_size(self, name: str) -> int:
        """Approximate JSON-schema size (bytes) of a tool, for the size cap.

        Memoized: get_filtered_schemas calls this per tool per step, and each
        call re-serialized the schema with json.dumps. Schemas only change on
        (re-)registration, which invalidates the cache.
        """
        cached = self._schema_size_cache.get(name)
        if cached is not None:
            return cached
        schema = self._get_universal_schema(name)
        if not schema:
            return 0
        try:
            size = len(json.dumps(schema, default=str))
        except Exception:  # noqa: BLE001 — never let sizing break schema emission
            size = _TYPICAL_TOOL_SCHEMA_BYTES
        self._schema_size_cache[name] = size
        return size

    def _get_universal_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """Return the universal-format schema for any registered tool by name."""
        if name in self.tools:
            return self.tools[name].definition.to_universal_schema()
        if name in self.http_tools:
            return self.http_tools[name].schema.to_universal_schema()
        if name in self.mcp_tools:
            return self.mcp_tools[name].schema.to_universal_schema()
        return None

    def get_tool_search_tool(self) -> "FunctionTool":
        """Return (and lazily build) the ``tool_search`` meta-tool.

        The tool is *not* inserted into ``self.tools``: it lives on its own
        attribute so it never leaks into ``list_tools()``, ``get_schemas()``,
        or any code that iterates the registry. ``execute_safe`` and
        ``get_filtered_schemas`` route to it explicitly.
        """
        from . import tool_search as _tool_search_mod

        if self._tool_search_tool is None:
            self._tool_search_tool = _tool_search_mod.build_tool_search_tool(self)
            self.execution_stats[self._tool_search_tool.name] = {
                "calls": 0,
                "successes": 0,
                "failures": 0,
                "total_time": 0.0,
            }
        return self._tool_search_tool

    def get_bridge_tools(
        self, exclude: Optional[Iterable[str]] = None
    ) -> List["FunctionTool"]:
        """Return (and lazily build) the three bridge tools.

        ``exclude`` names the tools already resident in the model's array —
        the always-load core. Those must NOT appear in the catalog: listing a
        tool as "available on demand" when it is already callable directly
        invites a pointless ``tool_describe``/``tool_call`` round-trip for
        something the model could have invoked immediately.

        Like ``get_tool_search_tool``, these live off ``self.tools`` so they
        never leak into ``list_tools()`` or any code that iterates the
        registry.

        The result is cached against a signature of the catalog contents. The
        catalog is embedded in ``tool_search``'s description, so re-rendering
        it every turn would produce a different tools array each iteration —
        the exact cache-invalidation this design exists to prevent.
        """
        from . import tool_bridge as _bridge

        excluded = set(exclude or ())
        deferred: List[tuple] = []
        for name, description, _metadata in self._iter_all_tool_entries():
            if name in excluded or name in _bridge.BRIDGE_TOOL_NAMES:
                continue
            deferred.append((name, description or ""))
        deferred.sort()

        signature = tuple(name for name, _ in deferred)
        if self._bridge_tools is None or self._bridge_signature != signature:
            self._bridge_tools = _bridge.build_bridge_tools(self, deferred=deferred)
            self._bridge_signature = signature
            for tool in self._bridge_tools:
                self.execution_stats.setdefault(
                    tool.name,
                    {"calls": 0, "successes": 0, "failures": 0, "total_time": 0.0},
                )
        return self._bridge_tools

    def get_filtered_schemas(
        self,
        provider: str,
        client=None,
        enabled_names: Optional[Iterable[str]] = None,
        pinned_names: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return schemas for the next LLM turn under ToolSearch.

        Always-visible (never evicted): the ``tool_search`` meta-tool, every
        ``always_load`` tool, and the **pinned** continuation tools
        (``pinned_names`` — e.g. a just-approved tool the model must call again;
        defaults to the active session's pinned set). Discovered tools
        (``enabled_names``, oldest → newest) then fill the remaining budget
        MOST-RECENT-FIRST. All other tools are hidden until ``tool_search``
        surfaces them.

        CAP: the active (non-meta) tool set is bounded by the provider-safe
        budget so the combined tool schema never trips the provider's grammar
        compiler ("Schema is too complex for compilation"). Without this, each
        ``tool_search`` call appends its top-N results to an unbounded enabled
        set, and a couple of searches push the active set past the limit. The
        cap only shrinks the SCHEMA PAYLOAD — an evicted tool stays executable
        (``execute_safe`` doesn't consult this list), so the model can still
        call a tool it discovered earlier even if it's no longer in the schema.
        Pinned tools are exempt from the cap so a continuation tool can never be
        evicted out from under the model mid-run.
        """
        # Build the meta-tool (lives off-registry so it never leaks into
        # legacy schema callers).
        meta_tool = self.get_tool_search_tool()

        always_set: set = set(self.get_always_load_names())

        # Pinned continuation tools (default: the active session's pinned set).
        if pinned_names is None:
            from . import tool_search as _tool_search_mod

            pinned_names = _tool_search_mod.get_pinned_tool_names()
        # Keep only pinned names that are real registered tools so a stale name
        # can't consume budget without producing a schema.
        pinned_set: set = {n for n in (pinned_names or ()) if self._has_registered_tool(n)}

        # Mandatory set is never evicted (always_load + pinned continuation).
        mandatory: set = always_set | pinned_set

        # Provider-safe budgets for NON-meta tools. ``tool_search_threshold`` is
        # the COUNT above which we gate (per provider — 12 for Anthropic); reserve
        # one slot for the always-sent meta-tool. We ALSO bound total schema SIZE,
        # because the provider's compiler trips on combined size and a few heavy
        # tools blow it at a low count. Never cap below the mandatory floor.
        non_meta_budget = max(len(mandatory), self.tool_search_threshold - 1)
        size_budget = max(1, self.tool_search_threshold) * _TYPICAL_TOOL_SCHEMA_BYTES

        # Discovered (non-mandatory) names, MOST-RECENT-FIRST.
        ordered = list(enabled_names or [])
        discovered_recent_first = [n for n in reversed(ordered) if n not in mandatory]

        # Fill discovered under BOTH the count and the size budget. The most-
        # recent discovered tool (idx 0) is always kept so a just-searched tool is
        # never hidden purely by size (which would cause a search→evict→search
        # loop); older tools are gated on cumulative size.
        used_size = sum(self._schema_size(n) for n in mandatory)
        remaining_count = max(0, non_meta_budget - len(mandatory))
        kept_discovered: List[str] = []
        for idx, name in enumerate(discovered_recent_first):
            if len(kept_discovered) >= remaining_count:
                break
            sz = self._schema_size(name)
            if idx > 0 and used_size + sz > size_budget:
                break
            kept_discovered.append(name)
            used_size += sz

        visible: set = mandatory | set(kept_discovered)

        evicted = len(discovered_recent_first) - len(kept_discovered)
        if evicted > 0:
            logger.info(
                "[TOOL_SEARCH] capped active tools to %d (+meta) for provider=%s "
                "count_budget=%d size~%dB/%dB (pinned=%d); evicted %d "
                "least-recently-discovered tool(s) from the schema (still executable)",
                len(visible),
                provider,
                non_meta_budget,
                used_size,
                size_budget,
                len(pinned_set),
                evicted,
            )

        schemas: List[Dict[str, Any]] = []

        def _format(universal_or_tool, formatter_obj) -> Dict[str, Any]:
            if client and hasattr(client, "convert_schema_to_provider_format"):
                return client.convert_schema_to_provider_format(
                    formatter_obj.to_universal_schema()
                )
            return formatter_obj.to_provider_format(provider)

        # Always include the meta-tool first.
        schemas.append(_format(meta_tool, meta_tool.definition))

        for name, tool in self.tools.items():
            if name not in visible:
                continue
            schemas.append(_format(tool, tool.definition))
        for name, http_tool in self.http_tools.items():
            if name not in visible:
                continue
            schemas.append(_format(http_tool, http_tool.schema))
        for name, mcp_tool in self.mcp_tools.items():
            if name not in visible:
                continue
            if client and hasattr(client, "convert_schema_to_provider_format"):
                schemas.append(
                    client.convert_schema_to_provider_format(mcp_tool.schema.to_universal_schema())
                )
            else:
                schemas.append(mcp_tool.to_provider_format(provider))

        return schemas

    def validate_tool_call(self, name: str, **kwargs) -> bool:
        """Validate a tool call against schema and allowlist."""
        # Resolve sanitized name back to original (for OpenAI compatibility)
        resolved_name = self._resolve_name(name)

        # The off-registry tool_search meta-tool is always valid when active.
        if (
            self._tool_search_tool is not None
            and resolved_name == self._tool_search_tool.name
        ):
            return True

        if (
            resolved_name not in self.tools
            and resolved_name not in self.http_tools
            and resolved_name not in self.mcp_tools
        ):
            return False

        if self.allowlist and resolved_name not in self.allowlist:
            return False

        try:
            if resolved_name in self.tools:
                tool = self.tools[resolved_name]
                tool.validate_inputs(**kwargs)
            elif resolved_name in self.http_tools:
                http_tool = self.http_tools[resolved_name]
                http_tool._validate_parameters(kwargs)
            elif resolved_name in self.mcp_tools:
                mcp_tool = self.mcp_tools[resolved_name]
                mcp_tool.validate_inputs(**kwargs)
            return True
        except Exception:
            return False

    async def execute_safe(self, tool_name: str, /, **kwargs) -> ToolResult:
        """Execute a tool with comprehensive error handling and stats tracking.

        Supports function tools, HTTP tools, and MCP tools.

        ``tool_name`` is positional-only so a model that passes a tool argument
        literally named ``tool_name`` lands it in ``**kwargs`` (a normal tool
        param) instead of colliding with this dispatch parameter.
        """
        # Resolve sanitized name back to original (for OpenAI compatibility)
        resolved_name = self._resolve_name(tool_name)

        if resolved_name in self.execution_stats:
            self.execution_stats[resolved_name]["calls"] += 1

        # Route the off-registry bridge tools, if built. `tool_call` never
        # reaches here — the tool executor unwraps it into a direct call to
        # the underlying tool before dispatch, so approval and context
        # injection see the real name (see ``tool_bridge.unwrap_bridge_call``).
        # `tool_search` and `tool_describe` are registry-internal helpers that
        # take no context, so they dispatch here directly.
        if self._bridge_tools:
            for bridge_tool in self._bridge_tools:
                if resolved_name != bridge_tool.name:
                    continue
                try:
                    result = await bridge_tool.acall(**kwargs)
                    stats = self.execution_stats.get(resolved_name)
                    if stats is not None:
                        stats["total_time"] += result.execution_time
                        if result.success:
                            stats["successes"] += 1
                        else:
                            stats["failures"] += 1
                    return result
                except Exception as e:
                    if resolved_name in self.execution_stats:
                        self.execution_stats[resolved_name]["failures"] += 1
                    return ToolResult(
                        name=resolved_name,
                        input=kwargs,
                        output=None,
                        error=f"{resolved_name} execution failed: {e}",
                        success=False,
                        metadata={"error_type": "tool_bridge_error"},
                    )

        # Route the off-registry tool_search meta-tool, if active.
        if (
            self._tool_search_tool is not None
            and resolved_name == self._tool_search_tool.name
        ):
            try:
                result = await self._tool_search_tool.acall(**kwargs)
                stats = self.execution_stats.get(resolved_name)
                if stats is not None:
                    stats["total_time"] += result.execution_time
                    if result.success:
                        stats["successes"] += 1
                    else:
                        stats["failures"] += 1
                return result
            except Exception as e:
                if resolved_name in self.execution_stats:
                    self.execution_stats[resolved_name]["failures"] += 1
                return ToolResult(
                    name=resolved_name,
                    input=kwargs,
                    output=None,
                    error=f"tool_search execution failed: {e}",
                    success=False,
                    metadata={"error_type": "tool_search_error"},
                )

        function_tool = self.get(tool_name)
        http_tool = self.get_http_tool(tool_name)
        mcp_tool = self.get_mcp_tool(tool_name)

        if not function_tool and not http_tool and not mcp_tool:
            # A name a registered native-MCP server serves is not missing — the
            # call was addressed to the wrong executor. Answering it with the
            # generic list of every LOCAL tool is actively misleading: the model
            # reads its own tool absent from a long list of others and concludes
            # the integration was revoked. It then stops, apologises, and asks
            # the user to reconnect something that was never disconnected.
            mcp_server_name = self.native_mcp_server_for_tool(resolved_name)
            if mcp_server_name:
                error_msg = (
                    f"Tool '{tool_name}' is served by the '{mcp_server_name}' MCP "
                    f"server and runs on the provider side, so it is not in the "
                    f"local tool list. It is still available — call it directly "
                    f"instead of treating it as missing, and do not tell the user "
                    f"the integration is disconnected."
                )
                if self.enable_logging:
                    logger.warning(
                        "Native-MCP tool '%s' (server '%s') was dispatched "
                        "locally — the call was routed as a client-side tool_use.",
                        resolved_name,
                        mcp_server_name,
                    )
                return ToolResult(
                    name=resolved_name,
                    input=kwargs,
                    output=None,
                    error=error_msg,
                    success=False,
                    metadata={
                        "error_type": "native_mcp_tool_misrouted",
                        "mcp_server_name": mcp_server_name,
                    },
                )

            all_tools = self.list_tools()
            error_msg = f"Tool '{tool_name}' not found. Available: {all_tools}"
            if self.enable_logging:
                logger.error(error_msg)

            return ToolResult(
                name=resolved_name,
                input=kwargs,
                output=None,
                error=error_msg,
                success=False,
                metadata={"error_type": "tool_not_found"},
            )

        if self.allowlist and resolved_name not in self.allowlist:
            error_msg = f"Tool '{resolved_name}' not in allowlist: {sorted(self.allowlist)}"
            if self.enable_logging:
                logger.error(error_msg)

            return ToolResult(
                name=resolved_name,
                input=kwargs,
                output=None,
                error=error_msg,
                success=False,
                metadata={"error_type": "allowlist_violation"},
            )

        # Control-flow exceptions (approval pauses) bubble through the
        # registry; wrapping them in a failure ToolResult would silently
        # discard the pause signal.
        try:
            from miiflow_agent.core.react.exceptions import (
                PlanApprovalRequired,
                ToolApprovalRequired,
            )
            _CONTROL_FLOW_EXCS: tuple = (PlanApprovalRequired, ToolApprovalRequired)
        except ImportError:  # pragma: no cover
            _CONTROL_FLOW_EXCS = ()

        try:
            if function_tool:
                result = await function_tool.acall(**kwargs)
            elif http_tool:
                result = await http_tool.execute(**kwargs)
            elif mcp_tool:
                result = await mcp_tool.execute(**kwargs)

            if resolved_name in self.execution_stats:
                stats = self.execution_stats[resolved_name]
                stats["total_time"] += result.execution_time
                if result.success:
                    stats["successes"] += 1
                else:
                    stats["failures"] += 1

            return result

        except _CONTROL_FLOW_EXCS:
            raise
        except Exception as e:
            error_msg = f"Registry error executing '{resolved_name}': {str(e)}"
            log_tool_failure(logger, error_msg, e)

            if resolved_name in self.execution_stats:
                self.execution_stats[resolved_name]["failures"] += 1

            return ToolResult(
                name=resolved_name,
                input=kwargs,
                output=None,
                error=error_msg,
                success=False,
                metadata={
                    "error_type": "registry_error",
                    "original_error": str(e),
                    "is_validation_error": is_tool_validation_error(e),
                },
            )

    async def execute_safe_with_context(self, tool_name: str, context: Any, /, **kwargs) -> ToolResult:
        """Execute tool with context as first parameter (Pydantic AI pattern).

        ``tool_name`` and ``context`` are positional-only: a model sometimes
        emits a tool argument literally named ``context`` (or ``tool_name``),
        and without this it would collide with these dispatch parameters
        (``got multiple values for argument 'context'``) and crash the call
        before the unknown-parameter filter below could drop it. Positional-only
        routes such args into ``**kwargs``, where they're either dropped as
        unknown or — if the tool genuinely declares them — passed through.
        """
        # Resolve sanitized name back to original (for OpenAI compatibility)
        resolved_name = self._resolve_name(tool_name)

        # Route the off-registry tool_search meta-tool. The meta-tool doesn't
        # take a context argument (it's a registry-internal helper), so we
        # delegate to execute_safe which already knows how to dispatch it.
        if (
            self._tool_search_tool is not None
            and resolved_name == self._tool_search_tool.name
        ):
            return await self.execute_safe(resolved_name, **kwargs)

        if resolved_name not in self.tools:
            available_tools = list(self.tools.keys()) + list(self.http_tools.keys())
            return ToolResult(
                name=resolved_name,
                input=kwargs,
                success=False,
                error=f"Tool '{tool_name}' not found. Available: {available_tools}",
            )

        if resolved_name in self.execution_stats:
            self.execution_stats[resolved_name]["calls"] += 1

        tool = self.tools[resolved_name]
        start_time = time.time()

        # Drop kwargs the tool doesn't declare in its schema. Some models
        # (observed across Claude Opus 4.6 and 4.7) cross-pollinate parameter
        # shapes between sibling tools — e.g. passing Google Ads `customer_id`
        # / `query` to the Meta Ads `meta_ads_insights` tool when both
        # platforms are connected. Anthropic's tool-use API doesn't enforce
        # `additionalProperties: false` server-side, so the extra keys reach
        # us. Silently dropping them lets the call proceed with the still-valid
        # subset; missing required params still surface as a normal
        # "missing required" error below, which is a much more actionable
        # signal for the model than "unknown parameter".
        if hasattr(tool, "definition") and hasattr(tool.definition, "parameters"):
            valid_params = set(tool.definition.parameters.keys())
            unknown_params = set(kwargs.keys()) - valid_params
            if unknown_params:
                logger.warning(
                    "Tool '%s' received unknown parameter(s): %s — dropping them; "
                    "valid parameters: %s",
                    resolved_name,
                    sorted(unknown_params),
                    sorted(valid_params),
                )
                kwargs = {k: v for k, v in kwargs.items() if k in valid_params}

        # Same control-flow propagation as the no-context path above —
        # exit_plan_mode and tool approval pauses bubble straight to
        # the orchestrator instead of materializing as failed
        # ToolResults that the loop would walk right past.
        try:
            from miiflow_agent.core.react.exceptions import (
                PlanApprovalRequired,
                ToolApprovalRequired,
            )
            _CONTROL_FLOW_EXCS: tuple = (PlanApprovalRequired, ToolApprovalRequired)
        except ImportError:  # pragma: no cover
            _CONTROL_FLOW_EXCS = ()

        try:
            if hasattr(tool, "fn"):
                if asyncio.iscoroutinefunction(tool.fn):
                    result = await tool.fn(context, **kwargs)
                else:
                    # to_thread over the deprecated get_event_loop() pattern;
                    # also propagates contextvars into the worker thread.
                    result = await asyncio.to_thread(
                        lambda: tool.fn(context, **kwargs)
                    )
            else:
                kwargs["context"] = context
                return await self.execute_safe(tool_name, **kwargs)

            # The result rule `FunctionTool.acall` applies (the host's
            # result adapter, then an explicit failure): a context-taking
            # tool's soft error is its failure too.
            execution_time = time.time() - start_time
            outcome = tool.result_of(
                result,
                name=resolved_name,
                inputs={"context": "<RunContext>", **kwargs},
                execution_time=execution_time,
                metadata={"execution_pattern": "first_param"},
            )

            if resolved_name in self.execution_stats:
                stats = self.execution_stats[resolved_name]
                stats["total_time"] += execution_time
                stats["successes" if outcome.success else "failures"] += 1
            return outcome

        except _CONTROL_FLOW_EXCS:
            raise
        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"Tool '{resolved_name}' failed: {str(e)}"
            log_tool_failure(logger, error_msg, e)

            if resolved_name in self.execution_stats:
                self.execution_stats[resolved_name]["failures"] += 1

            return ToolResult(
                name=resolved_name,
                input={"context": "<RunContext>", **kwargs},
                output=None,
                error=error_msg,
                success=False,
                execution_time=execution_time,
                metadata={
                    "execution_pattern": "first_param",
                    "error_type": type(e).__name__,
                    "is_validation_error": is_tool_validation_error(e),
                },
            )

    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get execution statistics for all tools."""
        stats = {}
        for tool_name, raw_stats in self.execution_stats.items():
            calls = raw_stats["calls"]
            successes = raw_stats["successes"]
            failures = raw_stats["failures"]
            total_time = raw_stats["total_time"]

            stats[tool_name] = {
                "calls": calls,
                "successes": successes,
                "failures": failures,
                "success_rate": successes / calls if calls > 0 else 0.0,
                "avg_time": total_time / calls if calls > 0 else 0.0,
                "total_time": total_time,
            }

        return stats

    def reset_stats(self) -> None:
        """Reset all execution statistics."""
        for tool_name in self.execution_stats:
            self.execution_stats[tool_name] = {
                "calls": 0,
                "successes": 0,
                "failures": 0,
                "total_time": 0.0,
            }
