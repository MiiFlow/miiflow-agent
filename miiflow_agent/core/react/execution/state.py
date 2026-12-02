"""Execution state management for ReAct orchestration.

This module provides a clean container for execution state, making it easy
to track progress and manage execution lifecycle.
"""

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

if TYPE_CHECKING:
    from ..safety import SteerRecord


@dataclass
class ExecutionState:
    """Encapsulates execution state for ReAct orchestration.

    This provides a clean container for all execution state, making it easy
    to track progress, reset between sessions, and reduce instance variable clutter.

    Attributes:
        current_step: Current step number (0-indexed, incremented before each step)
        steps: List of completed ReActStep objects
        start_time: Timestamp when execution started
        is_running: Whether execution is still in progress
        final_answer: The final answer when execution completes
        ready_for_answer: Flag indicating answer streaming has started
        accumulated_answer: Buffer for streaming answer chunks
    """

    current_step: int = 0
    steps: List[Any] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    is_running: bool = True
    final_answer: Optional[str] = None
    ready_for_answer: bool = False
    accumulated_answer: str = ""

    # Clarification state - set when a tool requests user clarification
    needs_clarification: bool = False
    background_wait: Optional[Dict[str, Any]] = None
    background_handoffs: List[Dict[str, Any]] = field(default_factory=list)
    background_handoff_finished: bool = False
    clarification_data: Optional[Dict[str, Any]] = None

    # Uncorrected local token estimate for the request most recently sized by
    # the context engine. Handed back to `ContextEngine.update_from_response`
    # once the provider reports what it actually counted, which is what trains
    # the estimator. Must stay UNCORRECTED — feeding back a calibrated
    # estimate makes the ratio converge to 1.0 regardless of accuracy and
    # silently disables the loop.
    last_estimated_prompt_tokens: Optional[int] = None

    # How many times the host's final-answer check (`ANSWER_CHECK_DEP`) has
    # sent an answer back this run. Bounded so a check the model cannot
    # satisfy never loops the run.
    answer_checks_failed: int = 0

    # Media store - maps media IDs to their URLs so subsequent tool calls
    # (e.g. image editing) can reference generated images via media_ref:<id>
    media_store: Dict[str, str] = field(default_factory=dict)

    # Ids in ``media_store`` the conversation has already shown: published as
    # MEDIA this run, or seeded from the thread's earlier messages. Anything
    # else the final answer references (e.g. a ref `read_file` handed out for
    # a saved image) is presented when the run finishes.
    presented_media_ids: Set[str] = field(default_factory=set)

    # Per-run citation-label counters, keyed by shortened tool name. Every
    # observation opens with `[ref:{short_tool_name}_{n}]` so the model can
    # cite the call it is reading; see `OutcomeRecording._mint_reference_label`.
    reference_label_counters: Dict[str, int] = field(default_factory=dict)

    # Content blocks queued by tools (via LlmBlockInjection) that must be
    # materialized on the next provider prompt. Drained immediately before
    # each LLM call in the orchestrator. Each entry is a serialized block
    # dict with a "type" key matching miiflow_agent.core.message blocks
    # ("text", "image_url", "video_url"). See analyze_creative for usage.
    pending_llm_blocks: List[Dict[str, Any]] = field(default_factory=list)

    # Structured failure info populated when a safety condition halts the
    # loop. Surfaced via ReActResult.metadata["failure"] so the dispatch
    # envelope can carry a real cause (tool, error, last input) up to the
    # parent agent — otherwise the parent only sees the canned "I ran into
    # repeated issues" fallback answer and has nothing to act on.
    failure_metadata: Optional[Dict[str, Any]] = None

    # Human-readable description of the safety condition that halted the loop,
    # set alongside failure_metadata. Read by the closing wrap-up turn so the
    # model is told WHY it must answer now — "you have used your tool budget"
    # produces a materially better closing message than a bare "answer now".
    halt_description: Optional[str] = None

    # Set when a safety condition steered the run instead of halting it
    # (``ReActOrchestrator._should_stop``), a ``safety.SteerRecord``. A run is
    # steered at most once; the next condition to fire halts it.
    steered: Optional["SteerRecord"] = None

    # Whether the once-per-run structural-history repair has been spent.
    # A provider 400 for tool_use/tool_result pairing triggers one repair +
    # resend (see message_repair.py); a second rejection propagates, because
    # repairing in a loop would hide a producer bug behind infinite retries.
    structural_repair_attempted: bool = False

    # How many unprocessable-media repairs this run has spent. Each strips the
    # media blocks of ONE message and resends (see
    # message_repair.strip_unprocessable_media); a history can hold several
    # bad blocks, so this is a small cap rather than a once-flag.
    media_repairs: int = 0

    # Interrupt ids recorded by THIS run (_record_interrupt). When a second
    # interrupt arrives in the same run (parallel dispatch_assistant batch),
    # the previously-active one is demoted into the checkpoint's
    # interrupt_queue instead of being silently dropped — but only if it was
    # raised by this run, so stale actives from old turns aren't resurrected.
    raised_interrupt_ids: List[str] = field(default_factory=list)

    def increment_step(self) -> int:
        """Increment and return the new step number."""
        self.current_step += 1
        return self.current_step

    def set_final_answer(self, answer: str) -> None:
        """Set the final answer and stop execution."""
        self.final_answer = answer
        self.is_running = False

    def add_step(self, step: Any) -> None:
        """Add a completed step to the execution history."""
        self.steps.append(step)

    def reset_answer_buffer(self) -> None:
        """Reset the answer accumulation state."""
        self.ready_for_answer = False
        self.accumulated_answer = ""

    @property
    def total_cost(self) -> float:
        """Calculate total cost across all steps."""
        return sum(getattr(step, "cost", 0.0) for step in self.steps)

    @property
    def total_tokens(self) -> int:
        """Calculate total tokens used across all steps."""
        return sum(getattr(step, "tokens_used", 0) for step in self.steps)

    @property
    def total_execution_time(self) -> float:
        """Calculate total execution time from start."""
        return time.time() - self.start_time

    @property
    def step_count(self) -> int:
        """Get the number of completed steps."""
        return len(self.steps)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize execution state to dictionary."""
        return {
            "current_step": self.current_step,
            "step_count": self.step_count,
            "is_running": self.is_running,
            "has_final_answer": self.final_answer is not None,
            "total_cost": self.total_cost,
            "total_tokens": self.total_tokens,
            "total_execution_time": self.total_execution_time,
        }
