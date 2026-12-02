"""Simplified event bus for ReAct events - eliminates duplicate emit methods.

Supports both legacy ReAct events and AG-UI protocol events.
"""

import asyncio
import logging
from typing import Any, Callable, Dict, List, Literal, Optional, TYPE_CHECKING, Union

from ..enums import ReActEventType
from ..models import ReActStep
from ..react_events import ReActEvent

if TYPE_CHECKING:
    from ..safety import SteerRecord

logger = logging.getLogger(__name__)

# Type alias for event format
EventFormat = Literal["react", "agui"]

# Optional AG-UI imports
try:
    from .agui_factory import AGUIEventFactory, AGUI_AVAILABLE
    if TYPE_CHECKING:
        from ag_ui.core import BaseEvent as AGUIBaseEvent
except ImportError:
    AGUIEventFactory = None
    AGUI_AVAILABLE = False
    if TYPE_CHECKING:
        AGUIBaseEvent = Any


class EventBus:
    """Event bus supporting both ReAct and AG-UI event formats.

    This event bus can operate in two modes:
    - "react": Emits legacy ReActEvent objects (default)
    - "agui": Emits AG-UI protocol events for ecosystem interoperability

    Usage:
        # Legacy mode (default)
        bus = EventBus()
        await bus.publish(EventFactory.thinking_chunk(1, "Hello", "Hello"))

        # AG-UI mode
        bus = EventBus(
            event_format="agui",
            thread_id="thread_123",
            message_id="msg_456"
        )
        await bus.publish(bus.agui_factory.text_message_content("Hello"))
    """

    def __init__(
        self,
        buffer_size: int = 100,
        event_format: EventFormat = "react",
        thread_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ):
        """Initialize the event bus.

        Args:
            buffer_size: Maximum number of events to buffer
            event_format: "react" for legacy events, "agui" for AG-UI protocol
            thread_id: Thread ID (required for agui format)
            message_id: Message ID (required for agui format)
        """
        self.buffer_size = buffer_size
        self.event_format = event_format
        self.event_buffer: List[Any] = []
        self.subscribers: List[Callable[[Any], None]] = []

        # AG-UI factory (only created if using agui format)
        self._agui_factory: Optional["AGUIEventFactory"] = None
        if event_format == "agui":
            if not AGUI_AVAILABLE:
                raise ImportError(
                    "AG-UI protocol not installed. Install with: pip install miiflow-agent[agui]"
                )
            if not thread_id or not message_id:
                raise ValueError(
                    "thread_id and message_id are required for AG-UI event format"
                )
            self._agui_factory = AGUIEventFactory(thread_id, message_id)

    @property
    def agui_factory(self) -> "AGUIEventFactory":
        """Get the AG-UI event factory.

        Raises:
            ValueError: If AG-UI format is not enabled

        Returns:
            The AGUIEventFactory instance
        """
        if not self._agui_factory:
            raise ValueError(
                "AG-UI factory not initialized. "
                "Set event_format='agui' with thread_id and message_id."
            )
        return self._agui_factory

    @property
    def is_agui_mode(self) -> bool:
        """Check if the event bus is in AG-UI mode."""
        return self.event_format == "agui"

    def subscribe(self, callback: Callable[[Any], None]):
        """Subscribe to events with a callback.

        Args:
            callback: Function to call when an event is published
        """
        self.subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Any], None]):
        """Remove a subscriber.

        Args:
            callback: The callback to remove
        """
        if callback in self.subscribers:
            self.subscribers.remove(callback)

    async def publish(self, event: Union[ReActEvent, "AGUIBaseEvent", Any]):
        """Publish an event to all subscribers.

        This method works with ReActEvent and AG-UI BaseEvent types. When in
        AG-UI mode, ReActEvents are auto-converted; events without an AG-UI
        equivalent are dropped.

        Args:
            event: The event to publish
        """
        # Auto-convert legacy events to AG-UI if in AG-UI mode
        if self.is_agui_mode and isinstance(event, ReActEvent):
            agui_event = self._convert_react_to_agui(event)
            if agui_event is None:
                return  # Skip events that don't have AG-UI equivalents
            event = agui_event

        # Add to buffer
        self.event_buffer.append(event)
        if len(self.event_buffer) > self.buffer_size:
            self.event_buffer.pop(0)

        # Notify all subscribers
        for callback in self.subscribers:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.exception(f"Error in event subscriber: {e}")

    def get_events(self, **filters) -> List[Any]:
        """Get filtered events from buffer using simple kwargs.

        Args:
            **filters: Attribute filters to apply

        Returns:
            List of matching events
        """
        if not filters:
            return self.event_buffer.copy()

        result = []
        for event in self.event_buffer:
            if all(
                getattr(event, key, None) == value
                or (isinstance(value, list) and getattr(event, key, None) in value)
                for key, value in filters.items()
            ):
                result.append(event)

        return result

    def clear_buffer(self):
        """Clear the event buffer."""
        self.event_buffer.clear()

    def _convert_react_to_agui(self, react_event: ReActEvent) -> Optional[Any]:
        """Convert a ReActEvent to an AG-UI event.

        This method is called automatically when the EventBus is in AG-UI mode.
        It maps ReAct event types to their AG-UI equivalents.

        Args:
            react_event: The ReActEvent to convert

        Returns:
            An AG-UI event, or None if the event should be skipped
        """
        if not self._agui_factory:
            return None

        from ..enums import ReActEventType
        import json

        event_type = react_event.event_type
        data = react_event.data

        if event_type == ReActEventType.STEP_START:
            return self._agui_factory.step_started(f"step_{react_event.step_number}")

        elif event_type == ReActEventType.THINKING_CHUNK:
            return self._agui_factory.thinking_chunk(
                data.get("delta", ""),
                data.get("content", "")
            )

        elif event_type == ReActEventType.THOUGHT:
            # Complete thought - emit as thinking custom event
            return self._agui_factory.custom("thought_complete", {
                "thought": data.get("thought", "")
            })

        elif event_type == ReActEventType.ACTION_PLANNED:
            action = data.get("action", "unknown")
            tool_description = data.get("tool_description")
            return self._agui_factory.tool_call_start(action, tool_description)

        elif event_type == ReActEventType.ACTION_EXECUTING:
            action = data.get("action", "unknown")
            args = data.get("action_input", {})
            # Emit tool_call_args with the arguments
            args_json = json.dumps(args) if isinstance(args, dict) else str(args)
            return self._agui_factory.tool_call_args(action, args_json)

        elif event_type == ReActEventType.OBSERVATION:
            action = data.get("action", "unknown")
            observation = data.get("observation", "")
            success = data.get("success", True)
            return self._agui_factory.tool_call_result(action, observation, success)

        elif event_type == ReActEventType.FINAL_ANSWER_CHUNK:
            delta = data.get("delta", "")
            # Start message if not already started
            if not self._agui_factory.message_started:
                # We need to emit message start first - caller will need to handle this
                # For now, just emit the content chunk
                pass
            return self._agui_factory.text_message_content(delta)

        elif event_type == ReActEventType.ANSWER_RETRACTED:
            # Optimistically streamed text_message_content turned out to be
            # preamble narration (a tool call followed) or a truncated/failed
            # answer. AG-UI has no native "unsay" event, so surface it as a
            # custom event — clients that understand it clear the in-progress
            # message; silently dropping it would leave the narration baked
            # into the assistant message.
            return self._agui_factory.custom(
                "answer_retracted",
                {
                    "retracted_text": data.get("retracted_text", ""),
                    "reason": data.get("reason", ""),
                },
            )

        elif event_type == ReActEventType.FINAL_ANSWER:
            # Final answer - emit message end
            return self._agui_factory.text_message_end()

        elif event_type == ReActEventType.ERROR:
            error_msg = data.get("error", "Unknown error")
            return self._agui_factory.run_error(error_msg)

        elif event_type == ReActEventType.STEP_COMPLETE:
            # Step complete with optional suggested actions
            suggested_actions = data.get("suggested_actions")
            if suggested_actions:
                return self._agui_factory.suggested_actions(suggested_actions)
            # Also emit step_finished
            return self._agui_factory.step_finished(f"step_{react_event.step_number}")

        elif event_type == ReActEventType.STOP_CONDITION:
            # Stop condition - emit as custom event
            return self._agui_factory.custom("stop_condition", {
                "stop_reason": data.get("stop_reason", ""),
                "description": data.get("description", "")
            })

        elif event_type == ReActEventType.INTERRUPT_REQUESTED:
            return self._agui_factory.custom("interrupt_requested", {
                "interrupt": data.get("interrupt", {})
            })

        return None

    async def publish_react_event(self, react_event: ReActEvent):
        """Publish a ReActEvent, converting to AG-UI format if in AG-UI mode.

        This is the preferred method for orchestrators to use. It automatically
        handles format conversion based on the EventBus mode.

        Args:
            react_event: The ReActEvent to publish
        """
        if self.is_agui_mode:
            # Convert to AG-UI format
            agui_event = self._convert_react_to_agui(react_event)
            if agui_event:
                await self.publish(agui_event)
        else:
            # Publish as-is
            await self.publish(react_event)


class EventFactory:
    """Factory for creating ReAct events - replaces duplicate emit_* methods."""
    
    @staticmethod
    def step_started(step_number: int) -> ReActEvent:
        """Create step start event."""
        return ReActEvent(
            event_type=ReActEventType.STEP_START,
            step_number=step_number,
            data={"step_number": step_number}
        )
    
    @staticmethod
    def thought(step_number: int, thought: str) -> ReActEvent:
        """Create thought event."""
        return ReActEvent(
            event_type=ReActEventType.THOUGHT,
            step_number=step_number,
            data={"thought": thought}
        )

    @staticmethod
    def thinking_chunk(step_number: int, delta: str, content: str, *, native: bool = False) -> ReActEvent:
        """Create thinking chunk event for real-time streaming."""
        return ReActEvent(
            event_type=ReActEventType.THINKING_CHUNK,
            step_number=step_number,
            data={"delta": delta, "content": content, "native": native}
        )

    @staticmethod
    def assistant_text(step_number: int, delta: str) -> ReActEvent:
        return ReActEvent(
            event_type=ReActEventType.ASSISTANT_TEXT,
            step_number=step_number,
            data={"delta": delta},
        )

    @staticmethod
    def action_streaming(
        step_number: int, action: str, tool_call_id: str = None
    ) -> ReActEvent:
        """A tool_use block just STARTED streaming — the name is known but the
        arguments are still being generated.

        Emitted so the UI can show the upcoming tool immediately: argument
        generation can run tens of seconds (e.g. dispatch task briefs) during
        which no other event fires, and ACTION_PLANNED only follows once the
        args are complete.
        """
        return ReActEvent(
            event_type=ReActEventType.ACTION_STREAMING,
            step_number=step_number,
            data={"action": action, "tool_call_id": tool_call_id},
        )

    @staticmethod
    def action_planned(step_number: int, action: str, action_input: dict, tool_description: str = None, tool_call_id: str = None, executor: str = None, server_name: str = None) -> ReActEvent:
        """Create action planned event.

        ``tool_call_id`` lets downstream consumers correlate this plan with its
        observation by id rather than by arrival order — required for parallel
        tool batches, where every action_planned fires before any observation.

        ``executor`` says WHO ran the call: ``None``/``"local"`` for a tool this
        process dispatched, ``"native_mcp"`` for one the provider executed
        server-side (``server_name`` then names the MCP server). Consumers that
        only render a tool row don't care, but anything that REPLAYS the call
        into a later request does: a provider-executed call must go back as an
        ``mcp_tool_use``/``mcp_tool_result`` pair, never as a local ``tool_use``
        — the local registry has no such tool and the call dies with
        "Tool 'x' not found". Deriving that from the ``mcptoolu_`` id prefix
        would be a second copy of the fact, so it is carried explicitly.
        """
        return ReActEvent(
            event_type=ReActEventType.ACTION_PLANNED,
            step_number=step_number,
            data={
                "action": action,
                "action_input": action_input,
                "tool_description": tool_description,
                "tool_call_id": tool_call_id,
                "executor": executor,
                "server_name": server_name,
            }
        )

    @staticmethod
    def action_executing(step_number: int, action: str, action_input: dict, tool_description: str = None, tool_call_id: str = None) -> ReActEvent:
        """Create action executing event."""
        return ReActEvent(
            event_type=ReActEventType.ACTION_EXECUTING,
            step_number=step_number,
            data={
                "action": action,
                "action_input": action_input,
                "status": "executing",
                "tool_description": tool_description,
                "tool_call_id": tool_call_id,
            }
        )

    @staticmethod
    def observation(step_number: int, observation: str, action: str, success: bool = True, tool_call_id: str = None, observation_ref: str = None, served_from_ledger: bool = False, executor: str = None, server_name: str = None, background_task_id: str = None) -> ReActEvent:
        """Create observation event.

        ``tool_call_id`` pairs the observation with the action_planned/executing
        event that has the same id. Without it, a consumer that tracks a single
        "current tool" pointer misattributes observations when tools run in a
        parallel batch (all plans emitted first, then all observations).

        ``observation_ref`` points at the canonically stored observation row
        (ObservationSink); downstream surfaces persist the ref plus a bounded
        excerpt instead of the full payload. ``served_from_ledger`` marks a
        result served from the dedupe gate without re-executing the tool.

        ``executor``/``server_name`` mirror ``action_planned`` — see there.
        """
        return ReActEvent(
            event_type=ReActEventType.OBSERVATION,
            step_number=step_number,
            data={
                "observation": observation,
                "action": action,
                "success": success,
                "tool_call_id": tool_call_id,
                "observation_ref": observation_ref,
                "background_task_id": background_task_id,
                "served_from_ledger": served_from_ledger,
                "executor": executor,
                "server_name": server_name,
            }
        )
    
    @staticmethod
    def step_complete(step_number: int, step: ReActStep) -> ReActEvent:
        """Create step complete event."""
        return ReActEvent(
            event_type=ReActEventType.STEP_COMPLETE,
            step_number=step_number,
            data={"step": step.to_dict(), "execution_time": step.execution_time, "cost": step.cost}
        )
    
    @staticmethod
    def final_answer(step_number: int, answer: str) -> ReActEvent:
        """Create final answer event."""
        return ReActEvent(
            event_type=ReActEventType.FINAL_ANSWER,
            step_number=step_number,
            data={"answer": answer}
        )

    @staticmethod
    def final_answer_chunk(step_number: int, delta: str, content: str) -> ReActEvent:
        """Create final answer chunk event for real-time streaming."""
        return ReActEvent(
            event_type=ReActEventType.FINAL_ANSWER_CHUNK,
            step_number=step_number,
            data={"delta": delta, "content": content}
        )

    @staticmethod
    def answer_retracted(
        step_number: int, retracted_text: str, reason: str
    ) -> ReActEvent:
        """Retract optimistically streamed answer text.

        Emitted when text that was streamed as FINAL_ANSWER_CHUNK turns out
        to be preamble narration (a local tool call followed, or the provider
        opened a native-MCP call it runs server-side), a truncated answer
        (max_tokens), or the orphaned fragment of a stream that died
        mid-answer (stream_error). Consumers must clear their accumulated
        answer buffer; on the tool_call/native_mcp_tool_call/max_tokens paths
        the retracted text re-arrives as a THINKING_CHUNK.
        reason: "tool_call" | "native_mcp_tool_call" | "max_tokens"
                | "stream_error".

        ``native_mcp_tool_call`` can fire more than once in a step: the
        provider keeps generating after each mcp_tool_result, so each MCP
        block start retracts only the text that preceded it.
        """
        return ReActEvent(
            event_type=ReActEventType.ANSWER_RETRACTED,
            step_number=step_number,
            data={"retracted_text": retracted_text, "reason": reason},
        )

    @staticmethod
    def error(step_number: int, error: str, error_type: str = "unknown") -> ReActEvent:
        """Create error event."""
        return ReActEvent(
            event_type=ReActEventType.ERROR,
            step_number=step_number,
            data={"error": error, "error_type": error_type}
        )
    
    @staticmethod
    def stop_condition(
        step_number: int,
        stop_reason: str,
        description: str,
        failure: Optional[Dict[str, Any]] = None,
        partial_results: Optional[List[Dict[str, Any]]] = None,
    ) -> ReActEvent:
        """Create stop condition event.

        ``failure`` carries structured diagnostic info for non-success stops
        (e.g. the last failing tool invocation when the loop halted via
        ``RepeatedToolErrorCondition``). Lets downstream consumers — like the
        dispatch envelope — propagate a real cause to the parent agent
        instead of swallowing it as an opaque "I ran into repeated issues"
        fallback answer.

        ``partial_results`` is its counterpart: the tool calls that SUCCEEDED
        before the halt, with their durable observation refs. A halted run has
        usually done real work, and reporting only the cause invites the caller
        to redo it — which is exactly how one production turn spent 29 minutes
        re-dispatching a child that had already retrieved everything it needed.
        """
        data: Dict[str, Any] = {"stop_reason": stop_reason, "description": description}
        if failure is not None:
            data["failure"] = failure
        if partial_results:
            data["partial_results"] = partial_results
        return ReActEvent(
            event_type=ReActEventType.STOP_CONDITION,
            step_number=step_number,
            data=data,
        )

    @staticmethod
    def safety_steer(step_number: int, record: "SteerRecord") -> ReActEvent:
        """A safety condition fired and the run was steered on instead of halted.

        A separate type from ``STOP_CONDITION`` on purpose: every consumer of
        that event (the dispatch envelope, the AG-UI stream, the log formatter,
        the host's turn outcome) reads it as "the run stopped", and this run
        did not. Hosts record it as a near-halt. ``record`` is a
        ``safety.SteerRecord``; ``data`` is its ``to_dict()``.
        """
        return ReActEvent(
            event_type=ReActEventType.SAFETY_STEER,
            step_number=step_number,
            data=record.to_dict(),
        )

    @staticmethod
    def interrupt_requested(step_number: int, interrupt: Any) -> ReActEvent:
        """Create the canonical human-in-the-loop interrupt event."""
        payload = interrupt.to_dict() if hasattr(interrupt, "to_dict") else interrupt
        return ReActEvent(
            event_type=ReActEventType.INTERRUPT_REQUESTED,
            step_number=step_number,
            data={"interrupt": payload},
        )

    @staticmethod
    def visualization(step_number: int, viz_data: dict, action: str) -> ReActEvent:
        """Create visualization event.

        This event is emitted when a tool returns a VisualizationResult,
        allowing the visualization data to be passed to the streaming service
        BEFORE the result is stringified (which would lose the data).

        Args:
            step_number: Current step number
            viz_data: The visualization data dict (from VisualizationResult.to_dict())
            action: The name of the tool that produced the visualization

        Returns:
            ReActEvent with VISUALIZATION type
        """
        return ReActEvent(
            event_type=ReActEventType.VISUALIZATION,
            step_number=step_number,
            data={
                "visualization": viz_data,
                "action": action,
            }
        )

    @staticmethod
    def media(step_number: int, media_data: dict, action: str) -> ReActEvent:
        """Create media event for inline image/video/audio rendering.

        Args:
            step_number: Current step number
            media_data: The media data dict (from MediaResult.to_dict())
            action: The name of the tool that produced the media

        Returns:
            ReActEvent with MEDIA type
        """
        return ReActEvent(
            event_type=ReActEventType.MEDIA,
            step_number=step_number,
            data={
                "media": media_data,
                "action": action,
            }
        )

    @staticmethod
    def artifact(step_number: int, artifact_data: dict, action: str) -> ReActEvent:
        """Create artifact event for a downloadable file (PDF, HTML, ...).

        Emitted BEFORE stringification so the host server can render + persist
        the binary payload and stream a user-facing SSE event.

        Args:
            step_number: Current step number
            artifact_data: The artifact data dict (from ArtifactResult.to_dict())
            action: The name of the tool that produced the artifact

        Returns:
            ReActEvent with ARTIFACT type
        """
        return ReActEvent(
            event_type=ReActEventType.ARTIFACT,
            step_number=step_number,
            data={
                "artifact": artifact_data,
                "action": action,
            }
        )

    @staticmethod
    def progress(step_number: int, snapshot) -> ReActEvent:
        """Create progress snapshot event.

        Args:
            step_number: Current step number
            snapshot: ProgressSnapshot instance

        Returns:
            ReActEvent with PROGRESS type
        """
        return ReActEvent(
            event_type=ReActEventType.PROGRESS,
            step_number=step_number,
            data={"progress": snapshot.to_dict() if hasattr(snapshot, 'to_dict') else snapshot}
        )

    @staticmethod
    def context_breakdown(decision: dict, step_number: int = 0) -> ReActEvent:
        """Create a context-sizing event.

        Carries the per-tier token breakdown (system / tools / conversation)
        alongside the compaction verdict, so a surface can render a
        context-usage meter and, more importantly, so "why was this turn slow"
        is answerable after the fact. A request that is 90% tool schemas and
        one that is 90% conversation look identical from a single total; only
        the split says which one to go fix.

        Args:
            decision: ``CompressionDecision.to_dict()``
            step_number: Step this sizing applies to (0 = pre-execution)
        """
        return ReActEvent(
            event_type=ReActEventType.CONTEXT_BREAKDOWN,
            step_number=step_number,
            data=decision,
        )

    @staticmethod
    def subagent_dispatch(
        step_number: int,
        sub_event: str,
        payload: dict,
        action: str = "dispatch_assistant",
    ) -> ReActEvent:
        """Create a sub-assistant dispatch event.

        These events stream from the dispatch_assistant tool out to the parent's
        event bus so the UI can render a nested SubagentPanel that updates
        progressively as the child runs.

        Args:
            step_number: Parent's current step number (the step in which dispatch fired).
            sub_event: One of "start", "progress", "complete", "failed",
                "thinking", "tool", "observation".
            payload: Sub-event specific data. Expected fields by sub_event:
                - start:      {subagent_id, subagent_path, handle, name, description, ...}
                - progress:   {subagent_id, subagent_path, chunk} (final-answer delta)
                - complete:   {subagent_id, subagent_path, result, status, duration_ms?}
                - failed:     {subagent_id, subagent_path, error, status, duration_ms?}
                - thinking:   {subagent_id, subagent_path, chunk} (intermediate-reasoning delta)
                - tool:       {subagent_id, subagent_path, tool_name, tool_description?, status}
                - observation:{subagent_id, subagent_path, tool_name, chunk, success}
              `subagent_path` is the full chain of subagent_ids from the root
              parent down to this event's emitter, used by the UI to nest
              chunks inside their parent's nestedChunks array. The emitter
              MUST include `subagent_path` in `payload`; the dispatch tool
              prepends its own subagent_id when forwarding nested events.
            action: Tool name that produced the dispatch ("dispatch_assistant").

        Returns:
            ReActEvent with SUBAGENT_DISPATCH type. `data` carries `sub_event` plus payload.
        """
        return ReActEvent(
            event_type=ReActEventType.SUBAGENT_DISPATCH,
            step_number=step_number,
            data={
                "sub_event": sub_event,
                "action": action,
                **payload,
            },
        )

    @staticmethod
    def llm_truncated(
        step_number: int,
        finish_reason: str,
        output_tokens,
        max_tokens,
        input_tokens=None,
        tool_names=None,
        accumulated_json_length=None,
        raw_prefix=None,
    ) -> ReActEvent:
        """Create LLM-truncated event.

        Emitted when the model hits max_tokens (with or without a tool_use block
        in flight). Carries enough context for postmortem queries — which tool
        was being attempted, how much JSON made it through, and what the
        accumulated buffer looked like — without log scraping.
        """
        return ReActEvent(
            event_type=ReActEventType.LLM_TRUNCATED,
            step_number=step_number,
            data={
                "finish_reason": finish_reason,
                "output_tokens": output_tokens,
                "max_tokens": max_tokens,
                "input_tokens": input_tokens,
                "tool_names": tool_names or [],
                "accumulated_json_length": accumulated_json_length,
                "raw_prefix": raw_prefix,
            },
        )
