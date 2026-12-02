"""Safety mechanisms for ReAct loops."""

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from ..tools.tool_bridge import canonical_call
from .enums import StopReason
from .models import ReActStep


# An observation registers as a soft tool error only when it carries an
# `'error': <truthy>` value. The pre-fix substring check matched any
# observation containing the literal `'error'` — including the very common
# success shape `{'handle': '...', 'status': 'completed', 'error': None}`
# returned by `dispatch_assistant`. That false positive collided with the
# loose signature (first 80 chars) and made N parallel dispatches to the
# same sub-agent handle look like N consecutive same-error invocations,
# tripping RepeatedToolErrorCondition and forcing the root to stop before
# it could call recommend_action on the dispatch results.
_TRUTHY_ERROR_VALUE_PATTERN = re.compile(
    # Match `'error':` or `"error":` followed by a quoted string value.
    # Excludes None / null / 0 / false (those don't start with a quote).
    r"""['"]error['"]\s*:\s*['"][^'"\s]"""
)


def step_calls(step: ReActStep) -> List[Tuple[Optional[str], Any]]:
    """Every call this step made, as the executor dispatched it
    (``canonical_call``). The steps record what the model emitted, which on a
    bridged run (the default for non-Anthropic providers) is ``tool_call`` for
    every tool; every condition identifies a call through this, so a steer
    names and forbids the real tool and the executor's pre-run check
    (``SafetyManager.refusal``, given the dispatched call) matches it."""
    invocations = getattr(step, "all_invocations", None)
    if invocations:
        return [canonical_call(inv.name, inv.inputs) for inv in invocations if inv.name]
    return [canonical_call(step.action, step.action_input)] if step.action else []


def invocation_names(step: ReActStep) -> List[str]:
    """Every tool this step called, not just the first one.

    ``step.action`` is a BACK-COMPAT MIRROR of ``tool_invocations[0]``
    (orchestrator ``_finalize_batch_step``), so a counting condition reading it
    sees one call per LLM turn no matter how many tools the turn actually ran.
    Frontier models emit parallel ``tool_use`` blocks routinely — 2-3 per turn
    is normal — so a cap expressed in calls was silently enforced in turns, at
    roughly a third of its nominal value and blind to the rest.

    Use this in any condition that COUNTS calls. Conditions that reason about
    the SEQUENCE of turns (``RepeatedActionsCondition``, ``InfiniteLoopDetector``)
    are deliberately left on the mirror: for them a batch step is one unit of
    model behaviour, and flattening it would change what "the same action twice
    in a row" means.
    """
    return [name for name, _ in step_calls(step) if name]


def is_pending_wait(step: ReActStep) -> bool:
    """Only all-successful wait batches may bypass repetition guards.

    Failures, mixed batches and terminal reads retain the normal guards.
    Total time, cost and step limits still apply to waiting.
    """
    invocations = step.all_invocations
    return bool(invocations) and not step.error and all(
        inv.pending_wait and inv.is_success for inv in invocations
    )


def make_hashable(obj: Any) -> Any:
    """
    Recursively convert an object to a hashable type.

    This is needed for creating signatures from tool inputs that may contain
    lists, dicts, or other unhashable types.

    Args:
        obj: Object to convert

    Returns:
        Hashable version of the object
    """
    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, dict):
        # Convert dict to frozenset of (key, hashable_value) tuples
        return frozenset((k, make_hashable(v)) for k, v in obj.items())
    elif isinstance(obj, (list, tuple)):
        # Convert list/tuple to tuple of hashable elements
        return tuple(make_hashable(item) for item in obj)
    elif isinstance(obj, set):
        # Convert set to frozenset of hashable elements
        return frozenset(make_hashable(item) for item in obj)
    elif isinstance(obj, frozenset):
        # Already hashable, but items might not be
        return frozenset(make_hashable(item) for item in obj)
    else:
        # For other types, try to convert to string as fallback
        return str(obj)


# Steps a run gets past its step cap when it reaches the cap for the first
# time. The steer that grants them tells the model to finish now: at most a
# call the answer cannot do without, then the answer. Five covers that with
# slack; more would turn the cap into a suggestion, since nothing else bounds
# a run that keeps working. The halt that follows (the cap firing a second
# time) still gets its tool-free wrap-up turn, so the total is the cap + 5 + 1,
# never open-ended.
STEER_STEP_EXTENSION = 5

# Every steer is a user-role message the runtime wrote. Without the label the
# model reads it as the person speaking and answers it ("Understood, I will
# stop calling...") instead of acting on it.
RUNTIME_NOTE = "[Runtime note — not from the user]"

_FINISH_NOW = (
    "Do not call {it} again. Finish the request with what you have, and say "
    "plainly what is still pending."
)


def _input_preview(inputs: Any, limit: int = 200) -> str:
    try:
        text = json.dumps(inputs, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(inputs)
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


@dataclass(frozen=True)
class Steer:
    """The one correction a condition proposes instead of halting the run.

    A value: building it changes nothing. ``SafetyManager.apply_steer`` is
    what applies it, after the orchestrator decides to.

    ``guidance`` becomes a user message (``message`` adds the runtime label),
    the way the recovery manager's RETRY_WITH_GUIDANCE is added. ``tools``
    names what tripped the condition, taken from the condition rather than
    from the run's last failing call (which can be any unrelated tool). With
    ``forbid_tools`` the guidance said not to call them again: the next call to
    one of them is refused before it runs and the run halts. ``only_input``
    narrows that to calls with this exact input, when only the input was shown
    to be the problem (a repeated identical call), so a corrected call still
    runs. ``extra_steps`` moves the step cap.
    """

    guidance: str
    tools: Tuple[str, ...] = ()
    forbid_tools: bool = False
    only_input: Optional[Dict[str, Any]] = None
    extra_steps: int = 0

    @property
    def message(self) -> str:
        return f"{RUNTIME_NOTE} {self.guidance}"


@dataclass(frozen=True)
class SteerRecord:
    """That a run was steered: what fired, why, and the tools it named.

    One shape from the orchestrator to the event, the result metadata and the
    host's turn outcome (``to_dict`` / ``from_dict`` at the JSON edges).
    """

    stop_reason: str
    description: str
    tools: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {"stop_reason": self.stop_reason, "description": self.description, "tools": list(self.tools)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SteerRecord":
        return cls(
            stop_reason=str(data["stop_reason"]),
            description=str(data.get("description") or ""),
            tools=tuple(data.get("tools") or ()),
        )


@dataclass
class StopCondition(ABC):
    """Abstract base class for stop conditions."""

    @abstractmethod
    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        """Check if the loop should stop."""
        pass

    def steer(self) -> Optional[Steer]:
        """The correction this condition proposes after ``should_stop``
        returned True, or ``None`` when it halts the first time: a budget or
        wall-clock limit, a forced stop, anything no instruction can fix, or a
        condition that has not tripped. A query: it changes nothing."""
        return None

    def apply_steer(self, steer: Steer) -> None:
        """Apply this condition's own part of a steer (the step cap moves)."""

    def reset(self) -> None:
        """Forget what the previous run left on the condition."""

    @abstractmethod
    def get_stop_reason(self) -> StopReason:
        """Get the reason for stopping."""
        pass

    @abstractmethod
    def get_description(self) -> str:
        """Get human-readable description of this condition."""
        pass


@dataclass
class MaxStepsCondition(StopCondition):
    """Stop after maximum number of steps."""

    max_steps: int = 25
    # Set by ``apply_steer`` and cleared by ``reset``. Assigned, never
    # incremented, so the cap can move at most once.
    extra_steps: int = field(default=0, compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        return current_step >= self.max_steps + self.extra_steps

    def steer(self) -> Optional[Steer]:
        return Steer(
            "You have reached the step limit. Finish now: answer with what you "
            "have, make a call only if the answer cannot be given without it, "
            "and say plainly what is still pending.",
            extra_steps=STEER_STEP_EXTENSION,
        )

    def apply_steer(self, steer: Steer) -> None:
        self.extra_steps = steer.extra_steps

    def reset(self) -> None:
        self.extra_steps = 0

    def get_stop_reason(self) -> StopReason:
        return StopReason.MAX_STEPS

    def get_description(self) -> str:
        return f"Maximum {self.max_steps + self.extra_steps} steps reached"


@dataclass
class MaxBudgetCondition(StopCondition):
    """Stop when cost exceeds budget."""

    max_budget: float

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        total_cost = sum(step.cost for step in steps)
        return total_cost >= self.max_budget

    def get_stop_reason(self) -> StopReason:
        return StopReason.MAX_BUDGET

    def get_description(self) -> str:
        return f"Budget limit of ${self.max_budget} exceeded"


@dataclass
class MaxTimeCondition(StopCondition):
    """Stop when execution time exceeds limit."""

    max_time_seconds: float
    start_time: float = None

    def __post_init__(self):
        if self.start_time is None:
            self.start_time = time.time()

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        elapsed = time.time() - self.start_time
        return elapsed >= self.max_time_seconds

    def get_stop_reason(self) -> StopReason:
        return StopReason.MAX_TIME

    def get_description(self) -> str:
        return f"Time limit of {self.max_time_seconds} seconds exceeded"


@dataclass
class RepeatedActionsCondition(StopCondition):
    """Stop when agent repeatedly calls same action with same parameters."""

    max_repeats: int = 3
    lookback_steps: int = 5
    # The repeated call, recorded by ``should_stop`` so the steer and the halt
    # name it. The alternative, the run's last FAILING call, can be any
    # unrelated tool (see ExcessiveSameToolCondition.tripped_tool).
    tripped_tool: Optional[str] = field(default=None, compare=False)
    tripped_input: Any = field(default=None, compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if len(steps) < self.max_repeats:
            return False

        # Look at recent steps for repeated patterns
        recent_steps = steps[-self.lookback_steps :] if self.lookback_steps else steps
        action_steps = [s for s in recent_steps if s.is_action_step]

        if len(action_steps) < self.max_repeats:
            return False

        # Check for identical actions in sequence
        last_actions = action_steps[-self.max_repeats :]

        if not last_actions:
            return False

        if any(is_pending_wait(step) for step in last_actions):
            return False

        first = canonical_call(last_actions[0].action, last_actions[0].action_input)
        for action_step in last_actions[1:]:
            if canonical_call(action_step.action, action_step.action_input) != first:
                return False

        self.tripped_tool, self.tripped_input = first
        return True

    def steer(self) -> Optional[Steer]:
        tool = self.tripped_tool
        if not tool:
            return None
        return Steer(
            f"You have called {tool} with the same input "
            f"({_input_preview(self.tripped_input)}) {self.max_repeats} times. "
            "Do not call it with that input again. Change the input only if a "
            "different call can answer what these could not; otherwise finish "
            "the request with what you have, and say plainly what is still pending.",
            tools=(tool,),
            forbid_tools=True,
            only_input=self.tripped_input if isinstance(self.tripped_input, dict) else None,
        )

    def reset(self) -> None:
        self.tripped_tool = None
        self.tripped_input = None

    def get_stop_reason(self) -> StopReason:
        return StopReason.REPEATED_ACTIONS

    def get_description(self) -> str:
        if self.tripped_tool:
            return f"Called {self.tripped_tool} with the same input {self.max_repeats} times in a row"
        return f"Repeated same action {self.max_repeats} times"


# Tools that are legitimately called many times in one turn and must NOT trip the
# excessive-same-tool guard. ``dispatch_assistant`` has its own per-turn DispatchCounter.
_EXCESSIVE_TOOL_EXEMPT = frozenset({"dispatch_assistant"})


@dataclass
class ExcessiveSameToolCondition(StopCondition):
    """Stop when ONE tool name is called too many times in a single turn, regardless of
    its arguments.

    ``RepeatedActionsCondition`` only catches IDENTICAL ``(tool, args)`` repeats. A model
    that *flails* — e.g. calling ``search_memory`` ~20× with slightly different queries,
    all fruitless — slips past it, burns the turn, and then tends to echo the last (empty)
    tool result as its final answer. This caps any single non-exempt tool's per-turn call
    count so the flail is halted early instead of running away.

    The cap counts CALLS, via ``invocation_names``. It used to read ``step.action``,
    which is the first-invocation mirror, so the nominal 8 was really "8 turns whose
    first tool was X" and every other tool in a parallel batch was uncounted. Both
    halves of that were wrong in production on 2026-08-04: a `postgres_run_query`
    exploration of an unfamiliar schema made 14 calls across 11 turns, the guard
    counted 8, halted the turn, and discarded 22 successful tool results and the
    answer the model had already assembled.

    Hence 20 rather than 8: accurate counting alone would have halted that run
    *earlier*, so the cap had to move with it. 20 leaves room for a real
    multi-query investigation (14 observed) while still bounding the ~20-call
    flail this exists for — and it now also catches flails the old counting could
    not see at all, since 3 parallel searches × 7 turns registered as 7.
    """

    max_same_tool: int = 20
    # The tool that tripped the cap, set by ``should_stop`` so the description
    # names it. Without it the halt was labelled only by the run's last FAILING
    # tool — on 2026-10-05 a run halted on its 20th ``log_decision`` read as
    # "(last tool: get_growth_evidence)", and the digest chased the wrong tool.
    tripped_tool: Optional[str] = field(default=None, compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        counts: Dict[str, int] = {}
        for s in steps:
            if is_pending_wait(s):
                continue
            for name in invocation_names(s):
                if name in _EXCESSIVE_TOOL_EXEMPT:
                    continue
                counts[name] = counts.get(name, 0) + 1
                if counts[name] >= self.max_same_tool:
                    self.tripped_tool = name
                    return True
        return False

    def steer(self) -> Optional[Steer]:
        tool = self.tripped_tool
        if not tool:
            return None
        # Not "the same result": this condition exists for calls whose input
        # varies. What is true is that the turn's allowance is spent.
        return Steer(
            f"You have reached this turn's limit for {tool}. {_FINISH_NOW.format(it='it')}",
            tools=(tool,),
            forbid_tools=True,
        )

    def reset(self) -> None:
        self.tripped_tool = None

    def get_stop_reason(self) -> StopReason:
        return StopReason.TOOL_VOLUME

    def get_description(self) -> str:
        if self.tripped_tool:
            return f"Called {self.tripped_tool} {self.max_same_tool}+ times in a single turn"
        return f"Called one tool {self.max_same_tool}+ times in a single turn"


@dataclass
class ErrorThresholdCondition(StopCondition):
    """Stop when too many consecutive errors occur."""

    max_consecutive_errors: int = 3
    # Every tool the failing steps called, batch members included; empty when
    # the failures were LLM calls that never chose a tool. ``None`` = untripped.
    tripped_tools: Optional[Tuple[str, ...]] = field(default=None, compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if len(steps) < self.max_consecutive_errors:
            return False

        # Check last N steps for consecutive errors
        recent_steps = steps[-self.max_consecutive_errors :]
        if not all(step.is_error_step for step in recent_steps):
            return False
        names: List[str] = []
        for step in recent_steps:
            for name in invocation_names(step):
                if name not in names:
                    names.append(name)
        self.tripped_tools = tuple(names)
        return True

    def steer(self) -> Optional[Steer]:
        if self.tripped_tools is None:
            return None
        # No "do not call it again": the failures may be unrelated calls, and
        # a different input to one of them can be the right next step.
        return Steer(
            "Your last calls failed. Change approach, or finish with what you "
            "have and say plainly what is still pending.",
            tools=self.tripped_tools,
        )

    def reset(self) -> None:
        self.tripped_tools = None

    def get_stop_reason(self) -> StopReason:
        return StopReason.ERROR_THRESHOLD

    def get_description(self) -> str:
        return f"Too many consecutive errors ({self.max_consecutive_errors})"


@dataclass
class RepeatedToolErrorCondition(StopCondition):
    """Stop when the same tool returns an error observation N times in a row.

    Complements ``ErrorThresholdCondition``, which only fires on step-level
    failures (``step.is_error_step``). Tool calls that return a dict with an
    ``error`` key are deliberately NOT classified as error steps so the LLM
    can react naturally to the observation. The intended behavior is one
    or two corrective retries, then move on.

    The failure mode this catches: the model keeps retrying the same tool
    with slightly different inputs, each attempt failing with the same
    error code (e.g., ``recommend_action`` schema validation failing on
    ``options_considered`` over and over). ``RepeatedActionsCondition``
    misses it because the input varies; ``InfiniteLoopDetector`` misses
    it for the same reason; ``ErrorThresholdCondition`` misses it because
    the observation-level errors don't propagate to step-level. Without
    this check the loop runs until ``MaxStepsCondition`` or
    ``MaxTimeCondition`` fires, which can take a long time and exhaust
    the caller's wall-clock budget (e.g., a Celery task's
    ``soft_time_limit``).

    Match on ``(tool_name, error_signature)``. The signature is a short
    fingerprint of the error message — stable across the model's input
    variations but distinct enough that different error codes are not
    collapsed together. Defaults are conservative: 3 consecutive failures
    of the same (tool, error) pair, looking at the last 8 invocations.
    """

    max_repeats: int = 3
    lookback_invocations: int = 8
    signature_length: int = 80
    tripped_tool: Optional[str] = field(default=None, compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        invocations = []
        for step in steps:
            for inv in getattr(step, "tool_invocations", None) or []:
                invocations.append(inv)

        if len(invocations) < self.max_repeats:
            return False

        recent = invocations[-self.lookback_invocations:]
        # Walk from the most recent backwards, looking for a streak of
        # ``max_repeats`` consecutive same-(tool, error_sig) errored
        # invocations. Streak resets on a successful invocation or a
        # mismatch.
        streak_key: Optional[tuple] = None
        streak_len = 0
        for inv in reversed(recent):
            key = self._error_key(inv)
            if key is None:
                # Non-error or unidentifiable invocation breaks the streak.
                break
            if streak_key is None:
                streak_key = key
                streak_len = 1
            elif key == streak_key:
                streak_len += 1
            else:
                break
            if streak_len >= self.max_repeats:
                self.tripped_tool = streak_key[0]
                return True
        return False

    def steer(self) -> Optional[Steer]:
        tool = self.tripped_tool
        if not tool:
            return None
        # Not "with the same input": the streak this catches is the model
        # varying its input and getting the same error back.
        return Steer(
            f"{tool} has failed the same way {self.max_repeats} times in a row. "
            f"{_FINISH_NOW.format(it='it')}",
            tools=(tool,),
            forbid_tools=True,
        )

    def reset(self) -> None:
        self.tripped_tool = None

    def _error_key(self, inv) -> Optional[tuple]:
        """Return ``(tool_name, error_signature)`` for an errored invocation,
        or None if this invocation didn't carry an error we should count.

        We inspect, in order of preference:
          - ``inv.error``: framework-level errors (transport, malformed
            tool_use, recovery-exhausted).
          - ``inv.observation``: the stringified tool return value. Most
            miiflow tools return a dict like ``{"error": "...", "code":
            "..."}`` when a call fails the business rules — this is
            JSON-serialized into the observation string. We treat any
            observation containing an ``error`` key marker as a soft
            error and use a code-prefix (when present) as the stable
            signature; otherwise fall back to a prefix of the message.
        """
        tool_name = getattr(inv, "name", None) or getattr(inv, "tool_name", None)
        if not tool_name:
            return None
        tool_name, _ = canonical_call(tool_name, getattr(inv, "inputs", None))

        framework_err = getattr(inv, "error", None)
        if framework_err:
            return (tool_name, str(framework_err)[: self.signature_length])

        observation = getattr(inv, "observation", None)
        if not isinstance(observation, str) or not observation:
            return None

        # Identify a soft tool error by `'error': '<truthy>'` —
        # observations carrying `'error': None` (the default success
        # shape for `dispatch_assistant` and many other tools) are
        # NOT errors. Without this distinction, a parallel batch of
        # 3+ successful dispatches to the same handle (same prefix
        # signature) was tripping the condition and stopping the root
        # agent before it could persist the results.
        if not _TRUTHY_ERROR_VALUE_PATTERN.search(observation):
            return None

        # Prefer the structured `code` field for the signature — codes
        # are stable across retries even when the model varies its
        # input, so a (tool, code) pair fingerprints the failure mode
        # exactly. Fall back to a leading prefix of the observation.
        code = self._extract_code(observation)
        if code:
            return (tool_name, f"code={code}")
        return (tool_name, observation[: self.signature_length])

    @staticmethod
    def _extract_code(observation: str) -> Optional[str]:
        """Best-effort extraction of a structured error ``code`` from a
        stringified tool return. Tolerates either ``'code': 'foo'`` or
        ``"code": "foo"`` quoting; returns None if not found.
        """
        for needle in ("'code': '", '"code": "'):
            start = observation.find(needle)
            if start < 0:
                continue
            start += len(needle)
            end = observation.find(needle[0], start)
            if end > start:
                return observation[start:end]
        return None

    def get_stop_reason(self) -> StopReason:
        return StopReason.REPEATED_TOOL_ERROR

    def get_description(self) -> str:
        if self.tripped_tool:
            return f"{self.tripped_tool} returned the same error {self.max_repeats} times in a row"
        return (
            f"Same tool returned the same error {self.max_repeats} times "
            "in a row"
        )


@dataclass
class InfiniteLoopDetector(StopCondition):
    """Detect various forms of infinite loops."""

    pattern_length: int = 3  # Minimum pattern length to detect
    min_repetitions: int = 2  # Minimum repetitions to consider a loop
    # The tools of the repeating pattern, in order of first appearance.
    tripped_tools: Tuple[str, ...] = field(default=(), compare=False)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if len(steps) < self.pattern_length * self.min_repetitions:
            return False

        # Extract action signatures for pattern matching
        action_signatures = []
        for index, step in enumerate(steps):
            if is_pending_wait(step):
                # A wait breaks a repeating pattern; removing it would join
                # unrelated reads on either side into an artificial loop.
                action_signatures.append(("pending_wait", index))
            elif step.is_action_step:
                # Convert action_input to hashable form for signature matching
                name, inputs = canonical_call(step.action, step.action_input)
                hashable_input = make_hashable(inputs) if inputs else None
                signature = (name, hashable_input)
                action_signatures.append(signature)

        if len(action_signatures) < self.pattern_length * self.min_repetitions:
            return False

        # Look for repeating patterns
        for pattern_len in range(self.pattern_length, len(action_signatures) // 2 + 1):
            if self._has_repeating_pattern(action_signatures, pattern_len):
                names: List[str] = []
                for signature in action_signatures[-pattern_len:]:
                    name = signature[0]
                    if isinstance(name, str) and name != "pending_wait" and name not in names:
                        names.append(name)
                self.tripped_tools = tuple(names)
                return True

        return False

    def steer(self) -> Optional[Steer]:
        if not self.tripped_tools:
            return None
        return Steer(
            f"You have called {', '.join(self.tripped_tools)} in the same repeating "
            f"sequence with the same inputs. {_FINISH_NOW.format(it='them')}",
            tools=self.tripped_tools,
            forbid_tools=True,
        )

    def reset(self) -> None:
        self.tripped_tools = ()

    def _has_repeating_pattern(self, signatures: List, pattern_length: int) -> bool:
        """Check if the list has a repeating pattern of given length."""
        if len(signatures) < pattern_length * self.min_repetitions:
            return False

        # Check if the last pattern_length * min_repetitions elements form a repeating pattern
        tail = signatures[-(pattern_length * self.min_repetitions) :]

        pattern = tail[:pattern_length]
        for i in range(self.min_repetitions):
            start_idx = i * pattern_length
            end_idx = start_idx + pattern_length
            if tail[start_idx:end_idx] != pattern:
                return False

        return True

    def get_stop_reason(self) -> StopReason:
        return StopReason.REPEATED_ACTIONS

    def get_description(self) -> str:
        return "Infinite loop pattern detected"


@dataclass
class ThinkingOnlyCondition(StopCondition):
    """Stop when agent repeatedly outputs only thinking without actions."""

    max_thinking_only_steps: int = 3

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if len(steps) < self.max_thinking_only_steps:
            return False

        # Check last N steps - if they all have thought but no action/answer, agent is stuck
        recent_steps = steps[-self.max_thinking_only_steps :]
        thinking_only_steps = [
            step for step in recent_steps if step.thought and not step.action and not step.answer
        ]

        return len(thinking_only_steps) >= self.max_thinking_only_steps

    def get_stop_reason(self) -> StopReason:
        return StopReason.FORCED_STOP

    def get_description(self) -> str:
        return f"Agent stuck in thinking-only mode for {self.max_thinking_only_steps} consecutive steps"


@dataclass
class EmptyResponseCondition(StopCondition):
    """Stop when LLM repeatedly returns completely empty responses.

    ``max_empty_responses`` is a retry budget, not just a detector: the loop
    appends a nudge after each empty turn, so N here allows N-1 recoveries. At
    2 that was a single retry, and it fired routinely on long report runs
    (2026-08-02: it ended three consecutive `google_ads_specialist` dispatches
    that had already retrieved their data). 4 leaves room for the model to
    recover while still bounding a genuinely stuck loop well inside max_steps.
    """

    max_empty_responses: int = 4

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if len(steps) < self.max_empty_responses:
            return False

        # Check last N steps - if they all have NO thought, NO action, and NO answer, LLM is stuck
        recent_steps = steps[-self.max_empty_responses :]
        empty_steps = [
            step
            for step in recent_steps
            if not step.thought and not step.action and not step.answer
        ]

        return len(empty_steps) >= self.max_empty_responses

    def get_stop_reason(self) -> StopReason:
        return StopReason.FORCED_STOP

    def get_description(self) -> str:
        return f"LLM returned {self.max_empty_responses} consecutive empty responses"


@dataclass
class CalledAfterSteerCondition(StopCondition):
    """Halt when the model calls a tool the steer told it not to call again.

    Added by ``SafetyManager.apply_steer``. The executor asks ``refuse`` before
    running each call (``SafetyManager.refusal``), so a forbidden call never
    runs: a non-gated write the steer named cannot happen one more time. The
    refusal halts the run at the next check. For an executor that does not ask,
    the steps since the steer are scanned as well, which halts after the call.
    Its stop reason is the steered condition's: the run is halting for the
    failure it was warned about.
    """

    tools: Tuple[str, ...] = ()
    only_input: Optional[Dict[str, Any]] = None
    stop_reason: StopReason = StopReason.REPEATED_ACTIONS
    called: Optional[str] = field(default=None, compare=False)

    def forbids(self, name: Optional[str], inputs: Any) -> bool:
        return name in self.tools and (self.only_input is None or inputs == self.only_input)

    def refuse(self, name: str, inputs: Any) -> Optional[str]:
        """The refusal the model reads instead of running a forbidden call."""
        if not self.forbids(name, inputs):
            return None
        self.called = name
        which = f"{name} with that input" if self.only_input is not None else name
        return (
            f"Not run: the runtime asked you not to call {which} again. "
            "Finish the request with what you have, and say plainly what is still pending."
        )

    def should_stop(self, steps: List[ReActStep], current_step: int) -> bool:
        if self.called is not None:
            return True
        for step in steps:
            for name, inputs in step_calls(step):
                if self.forbids(name, inputs):
                    self.called = name
                    return True
        return False

    def get_stop_reason(self) -> StopReason:
        return self.stop_reason

    def get_description(self) -> str:
        return f"Called {self.called} again after the runtime asked it not to"


#: The stop reasons a run is steered on by default: the ones an instruction
#: to the model can fix. Budget, wall clock, forced stops (provider faults)
#: and recovery halts are not here and halt the first time.
DEFAULT_STEERABLE_REASONS: FrozenSet[StopReason] = frozenset(
    {
        StopReason.REPEATED_ACTIONS,
        StopReason.REPEATED_TOOL_ERROR,
        StopReason.ERROR_THRESHOLD,
        StopReason.TOOL_VOLUME,
        StopReason.MAX_STEPS,
    }
)


class SafetyManager:
    """Manages all safety conditions for ReAct loop."""

    def __init__(
        self,
        max_steps: int = 25,
        max_budget: Optional[float] = None,
        max_time_seconds: Optional[float] = None,
        max_repeated_actions: int = 3,
        max_same_tool_calls: int = 20,
        max_consecutive_errors: int = 3,
        max_repeated_tool_errors: int = 3,
        max_thinking_only_steps: int = 3,
        max_empty_responses: int = 4,
        enable_loop_detection: bool = True,
        steerable_reasons: Optional[Iterable[Any]] = None,
    ):
        self.conditions: List[StopCondition] = []

        # Always enforce max steps
        self.conditions.append(MaxStepsCondition(max_steps))

        # Optional conditions
        if max_budget:
            self.conditions.append(MaxBudgetCondition(max_budget))

        if max_time_seconds:
            self.conditions.append(MaxTimeCondition(max_time_seconds))

        if max_repeated_actions > 0:
            self.conditions.append(RepeatedActionsCondition(max_repeated_actions))

        if max_same_tool_calls > 0:
            self.conditions.append(ExcessiveSameToolCondition(max_same_tool_calls))

        if max_consecutive_errors > 0:
            self.conditions.append(ErrorThresholdCondition(max_consecutive_errors))

        if max_repeated_tool_errors > 0:
            self.conditions.append(
                RepeatedToolErrorCondition(max_repeats=max_repeated_tool_errors)
            )

        if max_thinking_only_steps > 0:
            self.conditions.append(ThinkingOnlyCondition(max_thinking_only_steps))

        if max_empty_responses > 0:
            self.conditions.append(EmptyResponseCondition(max_empty_responses))

        if enable_loop_detection:
            self.conditions.append(InfiniteLoopDetector())

        # Which stop reasons may steer this run (None = the defaults). A host
        # that treats a reason as something other than a failure turns it off:
        # the durable batch host resumes a run that hit its step cap in a later
        # slice, and a steer would turn that yield into a partial result.
        self.steerable_reasons: FrozenSet[StopReason] = frozenset(
            StopReason(r) for r in (DEFAULT_STEERABLE_REASONS if steerable_reasons is None else steerable_reasons)
        )
        self.start_run()

    def start_run(self) -> None:
        """Forget the previous run: its steer and what conditions recorded."""
        for condition in self.conditions:
            condition.reset()
        # The condition that steered this run, and how many steps the run had
        # taken then. Only that condition is restarted at the steer.
        self.steered: Optional[StopCondition] = None
        self.steer_boundary = 0
        self.after_steer: Optional[CalledAfterSteerCondition] = None

    def step_cap(self, default: int = 25) -> int:
        """The run's current step cap, including a steer's extension."""
        for condition in self.conditions:
            if isinstance(condition, MaxStepsCondition):
                return condition.max_steps + condition.extra_steps
        return default

    def proposed_steer(self, condition: StopCondition) -> Optional[Steer]:
        """The steer for ``condition``, or None when the run must halt: it was
        already steered, the reason is not steerable here, or the condition
        offers none."""
        if self.steered is not None or condition.get_stop_reason() not in self.steerable_reasons:
            return None
        return condition.steer()

    def apply_steer(self, condition: StopCondition, steer: Steer, steps_taken: int) -> None:
        """Spend the run's one steer on ``condition``."""
        condition.apply_steer(steer)
        self.steered = condition
        self.steer_boundary = steps_taken
        if steer.forbid_tools and steer.tools:
            self.after_steer = CalledAfterSteerCondition(
                tools=steer.tools,
                only_input=steer.only_input,
                stop_reason=condition.get_stop_reason(),
            )

    def refusal(self, tool_name: str, inputs: Any) -> Optional[str]:
        """Why a call must not run, read by the executor before every call
        (``AgentToolExecutor.call_guard``), or None to run it."""
        if self.after_steer is None:
            return None
        return self.after_steer.refuse(tool_name, inputs)

    def should_stop(self, steps: List[ReActStep], current_step: int) -> Optional[StopCondition]:
        """The condition the loop must act on at this check, or None.

        Every condition is checked, and one that would halt outright wins over
        one that would steer, so a budget or time cap firing at the same check
        as the step cap halts the run. After a steer, only the condition that
        steered (and the forbidden-tool check) looks at the steps since it, so
        the steps that tripped it cannot trip it again before the model has
        acted. Every other condition still counts the whole run.
        """
        since_steer = steps[self.steer_boundary :]
        checks: List[StopCondition] = list(self.conditions)
        if self.after_steer is not None:
            checks.append(self.after_steer)
        fired = [
            condition
            for condition in checks
            if condition.should_stop(
                since_steer if condition is self.steered or condition is self.after_steer else steps,
                current_step,
            )
        ]
        for condition in fired:
            if self.proposed_steer(condition) is None:
                return condition
        # Several steerable conditions at one check: the one whose steer
        # forbids a tool wins (a repeated tool error over the generic error
        # streak), so the guidance says what not to call again.
        specific = [c for c in fired if (steer := self.proposed_steer(c)) is not None and steer.forbid_tools]
        return (specific or fired)[0] if fired else None

    def get_status_summary(self, steps: List[ReActStep], current_step: int) -> Dict[str, Any]:
        """Get current status against all safety conditions."""
        total_cost = sum(step.cost for step in steps)
        total_time = sum(step.execution_time for step in steps)
        error_count = sum(1 for step in steps if step.is_error_step)

        return {
            "current_step": current_step,
            "total_steps": len(steps),
            "total_cost": total_cost,
            "total_time": total_time,
            "error_count": error_count,
            "conditions": [
                {
                    "type": type(condition).__name__,
                    "description": condition.get_description(),
                    "triggered": condition.should_stop(steps, current_step),
                }
                for condition in self.conditions
            ],
        }
