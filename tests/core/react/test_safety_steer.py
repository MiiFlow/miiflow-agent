"""A safety condition steers the run once before it halts it.

Production, 2026-12-02: a thread halted by a safety condition mid-publish
left the person to ask again. One sentence to the model (you are repeating X,
stop and finish) is often enough to get the answer the halt threw away. So
the first firing of a condition an instruction can fix appends that sentence
and lets the loop go on; the next firing of anything halts as before.

These drive the REAL `ReActOrchestrator.execute` loop with a scripted
reasoning step, so the decision, the guidance message, the window restart and
the events are asserted as the loop produces them.
"""

from unittest.mock import MagicMock

import pytest

from miiflow_agent import Message, RunContext
from miiflow_agent.core.message import MessageRole
from miiflow_agent.core.react.enums import ReActEventType, StopReason
from miiflow_agent.core.react.models import ReActStep, ToolInvocation
from miiflow_agent.core.react.orchestrator import ReActOrchestrator
from miiflow_agent.core.react.safety import (
    DEFAULT_STEERABLE_REASONS,
    RUNTIME_NOTE,
    STEER_STEP_EXTENSION,
    ErrorThresholdCondition,
    ExcessiveSameToolCondition,
    InfiniteLoopDetector,
    MaxStepsCondition,
    RepeatedActionsCondition,
    RepeatedToolErrorCondition,
    SafetyManager,
)


class _Bus:
    def __init__(self):
        self.events = []

    async def publish(self, event):
        self.events.append(event)

    def of(self, event_type):
        return [e for e in self.events if e.event_type == event_type]


def _note(text):
    return f"{RUNTIME_NOTE} {text}"


def _call(tool, observation="ok", **inputs):
    inv = ToolInvocation(tool_call_id=f"toolu_{tool}", name=tool, inputs=inputs, observation=observation)
    return ReActStep(
        step_number=0, thought="", action=tool, action_input=inputs, observation=observation, tool_invocations=[inv]
    )


def _soft_error(tool, code="bad_input", **inputs):
    return _call(tool, observation=f"{{'error': 'rejected', 'code': '{code}'}}", **inputs)


def _broken(tool):
    """A step-level failure (`is_error_step`), the kind ErrorThreshold counts."""
    return ReActStep(step_number=0, thought="", action=tool, action_input={}, error="tool crashed")


def _answer(text="done"):
    return ReActStep(step_number=0, thought="", answer=text)


async def _run(script, safety: SafetyManager):
    """Run the real loop over `script`; one scripted step per reasoning turn.

    Returns (result, orch, bus, halts, guidance) where `halts` holds the halt
    description each wrap-up was given and `guidance` every user message the
    loop added after the query.
    """
    bus = _Bus()
    orch = ReActOrchestrator(
        tool_executor=MagicMock(),
        event_bus=bus,
        safety_manager=safety,
        recovery_manager=None,
        context_compressor=None,
    )
    # Fresh step objects: a script may list the same step several times.
    remaining = [s.model_copy() if hasattr(s, "model_copy") else __import__("copy").copy(s) for s in script]
    halts = []

    async def step(context, state):
        assert remaining, f"loop asked for step {state.current_step} past the script"
        s = remaining.pop(0)
        s.step_number = state.current_step
        return s

    async def answer_after_halt(context, state):
        halts.append(state.halt_description)
        state.final_answer = "wrapped up"
        return True

    orch._execute_reasoning_step_native = step
    orch._answer_after_halt = answer_after_halt
    context = RunContext(deps={}, messages=[Message.user("Build the plan")])
    result = await orch.execute("", context)
    guidance = [
        m.content for m in context.messages if m.role == MessageRole.USER and m.content != "Build the plan"
    ]
    return result, orch, bus, halts, guidance


FINISH = "Do not call it again. Finish the request with what you have, and say plainly what is still pending."
NOT_THAT_INPUT = (
    "Do not call it with that input again. Change the input only if a different call can answer "
    "what these could not; otherwise finish the request with what you have, and say plainly what "
    "is still pending."
)


class TestSteerOnceThenContinue:
    async def test_repeated_actions_steers_and_the_run_answers(self):
        result, _orch, bus, halts, guidance = await _run(
            [_call("get_plan", id="p1")] * 3 + [_answer("Plan ready; budget still pending.")],
            SafetyManager(max_steps=25),
        )

        assert halts == []
        assert result.final_answer == "Plan ready; budget still pending."
        assert result.stop_reason == StopReason.ANSWER_COMPLETE
        assert guidance == [
            _note(
                f'You have called get_plan with the same input ({{"id": "p1"}}) 3 times. {NOT_THAT_INPUT}'
            )
        ]
        assert bus.of(ReActEventType.STOP_CONDITION) == []
        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert steer.data == {
            "stop_reason": "repeated_actions",
            "description": "Called get_plan with the same input 3 times in a row",
            "tools": ["get_plan"],
        }
        assert result.metadata["steered"] == steer.data
        assert "failure" not in result.metadata

    async def test_guidance_names_the_repeated_tool_not_an_earlier_failure(self):
        """The halt's `last_tool` is the run's last FAILING call. Here that is
        get_growth_evidence, which has nothing to do with the repeat."""
        _result, _orch, bus, _halts, guidance = await _run(
            [_soft_error("get_growth_evidence")] + [_call("log_decision", c="s1")] * 3 + [_answer()],
            SafetyManager(max_steps=25),
        )

        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert steer.data["tools"] == ["log_decision"]
        assert "log_decision" in guidance[0]
        assert "get_growth_evidence" not in guidance[0]

    async def test_repeated_tool_error_names_its_tool(self):
        _result, _orch, bus, halts, guidance = await _run(
            [_soft_error("recommend_action", n=i) for i in range(3)] + [_answer()],
            SafetyManager(max_steps=25),
        )

        assert halts == []
        assert bus.of(ReActEventType.SAFETY_STEER)[0].data["stop_reason"] == "repeated_tool_error"
        assert guidance == [_note(f"recommend_action has failed the same way 3 times in a row. {FINISH}")]

    async def test_error_threshold_names_every_tool_of_the_failing_batches(self):
        batch = ReActStep(
            step_number=0,
            thought="",
            action="a",
            error="every call failed",
            tool_invocations=[ToolInvocation(name="a", error="x"), ToolInvocation(name="b", error="x")],
        )
        _result, _orch, bus, halts, guidance = await _run(
            [batch, _broken("c"), _broken("c"), _answer()],
            SafetyManager(max_steps=25),
        )

        assert halts == []
        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert steer.data["stop_reason"] == "error_threshold"
        assert steer.data["tools"] == ["a", "b", "c"]
        assert guidance == [
            _note(
                "Your last calls failed. Change approach, or finish with what you have and say plainly "
                "what is still pending."
            )
        ]

    async def test_tool_volume_says_the_turns_limit_is_reached(self):
        _result, _orch, bus, halts, guidance = await _run(
            [_call("search_memory", q=str(i)) for i in range(4)] + [_answer()],
            SafetyManager(max_steps=25, max_same_tool_calls=4),
        )

        assert halts == []
        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert (steer.data["stop_reason"], steer.data["tools"]) == ("tool_volume", ["search_memory"])
        assert guidance == [_note(f"You have reached this turn's limit for search_memory. {FINISH}")]

    async def test_a_repeating_sequence_names_all_its_tools(self):
        cycle = [_call("list_campaigns"), _call("get_performance", c="1"), _call("get_plan", id="p")]
        _result, _orch, bus, halts, guidance = await _run(
            cycle * 2 + [_answer()], SafetyManager(max_steps=25)
        )

        assert halts == []
        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert steer.data["stop_reason"] == "repeated_actions"
        assert steer.data["tools"] == ["list_campaigns", "get_performance", "get_plan"]
        assert guidance == [
            _note(
                "You have called list_campaigns, get_performance, get_plan in the same repeating sequence "
                "with the same inputs. Do not call them "
                "again. Finish the request with what you have, and say plainly what is still pending."
            )
        ]

    async def test_max_steps_extends_the_cap_once(self):
        result, _orch, bus, halts, guidance = await _run(
            [_call("read", n=i) for i in range(4)] + [_answer()],
            SafetyManager(max_steps=4),
        )

        assert halts == []
        assert result.final_answer == "done"
        (steer,) = bus.of(ReActEventType.SAFETY_STEER)
        assert steer.data == {"stop_reason": "max_steps", "description": "Maximum 4 steps reached", "tools": []}
        assert guidance == [
            _note(
                "You have reached the step limit. Finish now: answer with what you have, make a call only "
                "if the answer cannot be given without it, and say plainly what is still pending."
            )
        ]


class TestTheSecondFiringHalts:
    async def test_the_same_condition_again_halts(self):
        result, _orch, bus, halts, _guidance = await _run(
            [_call("get_plan", id="p1")] * 3 + [_call("other", n=i) for i in range(2)] + [_call("x", a=1)] * 3,
            SafetyManager(max_steps=25),
        )

        assert halts == ["Called x with the same input 3 times in a row"]
        assert result.final_answer == "wrapped up"
        assert len(bus.of(ReActEventType.SAFETY_STEER)) == 1
        (stop,) = bus.of(ReActEventType.STOP_CONDITION)
        assert stop.data["stop_reason"] == "repeated_actions"
        # The near-halt stays on the record of a run that halted after all.
        assert result.metadata["steered"]["tools"] == ["get_plan"]
        assert result.metadata["failure"]["stop_reason"] == "repeated_actions"

    async def test_calling_the_named_tool_again_halts_at_once(self):
        """The guidance said "do not call it again": one more call is enough."""
        _result, _orch, bus, halts, _guidance = await _run(
            [_call("get_plan", id="p1")] * 4 + [_answer()],
            SafetyManager(max_steps=25),
        )

        assert halts == ["Called get_plan again after the runtime asked it not to"]
        assert bus.of(ReActEventType.STOP_CONDITION)[0].data["stop_reason"] == "repeated_actions"

    async def test_a_corrected_input_after_a_repeat_still_runs(self):
        """Devin review (63fa08f18): the repeat proved one input wrong, not the
        tool. Three snapshots of a pending publication, then the same read
        with a wait, is the right next call (prod 2026-12-01, Chrono)."""
        snapshot = _call("get_ad_plan_publication", run_id="r1", wait_seconds=0)
        _result, _orch, bus, halts, _guidance = await _run(
            [snapshot] * 3 + [_call("get_ad_plan_publication", run_id="r1", wait_seconds=20), _answer()],
            SafetyManager(max_steps=25),
        )

        assert halts == []
        assert bus.of(ReActEventType.STOP_CONDITION) == []

    async def test_a_bridged_repeat_names_and_forbids_the_real_tool(self):
        """Devin review (29c28d61): on the tool bridge (non-Anthropic providers)
        every step records `tool_call`, so the steer named and forbade the
        wrapper and the executor's check, given the unwrapped call, never matched."""
        snapshot = _call("tool_call", name="get_ad_plan_publication", arguments={"run_id": "r1", "wait_seconds": 0})
        waited = _call("tool_call", name="get_ad_plan_publication", arguments={"run_id": "r1", "wait_seconds": 20})
        safety = SafetyManager(max_steps=25)
        _result, _orch, bus, halts, guidance = await _run([snapshot] * 3 + [waited, _answer()], safety)

        assert halts == []
        assert guidance[0].startswith(
            _note('You have called get_ad_plan_publication with the same input ({"run_id": "r1", "wait_seconds": 0})')
        )
        assert bus.of(ReActEventType.SAFETY_STEER)[0].data["tools"] == ["get_ad_plan_publication"]
        assert safety.refusal("get_ad_plan_publication", {"run_id": "r1", "wait_seconds": 0})
        assert safety.refusal("tool_call", {"name": "x"}) is None

    async def test_a_tool_the_steer_forbade_is_refused_before_it_runs(self):
        """Devin review (63fa08f18): the forbidden call was detected only after it
        had executed, one more write than the pre-steer halt allowed. The
        executor asks the steer first, so the tool body never runs."""
        from miiflow_agent.core.react.tool_executor import AgentToolExecutor
        from miiflow_agent.core.tools import ToolRegistry, tool

        ran = []

        @tool(name="publish")
        async def publish(plan: str) -> str:
            """Publish a plan."""
            ran.append(plan)
            return "published"

        registry = ToolRegistry()
        registry.register(publish)
        agent = MagicMock()
        agent.tool_registry = registry
        executor = AgentToolExecutor(agent)
        executor._tool_registry = registry
        safety = SafetyManager(max_steps=25)
        ReActOrchestrator(tool_executor=executor, event_bus=_Bus(), safety_manager=safety)

        condition = next(c for c in safety.conditions if isinstance(c, RepeatedActionsCondition))
        assert condition.should_stop([_call("publish", plan="a")] * 3, 3)
        safety.apply_steer(condition, safety.proposed_steer(condition), 3)

        refused = await executor.execute_tool("publish", {"plan": "a"})
        assert ran == []
        assert refused.is_refusal
        assert "Not run" in refused.output
        assert safety.should_stop([_call("publish", plan="a")] * 3 + [_call("publish", plan="a")], 4) is safety.after_steer

        corrected = await executor.execute_tool("publish", {"plan": "b"})
        assert corrected.success and ran == ["b"]

    async def test_a_bridged_call_the_steer_forbade_never_runs(self):
        """The same, through `tool_call`: the steer is tripped by bridged steps
        and the bridged call is refused before the target's body runs."""
        from miiflow_agent.core.react.tool_executor import AgentToolExecutor
        from miiflow_agent.core.tools import ToolRegistry, tool

        ran = []

        @tool(name="publish")
        async def publish(plan: str) -> str:
            """Publish a plan."""
            ran.append(plan)
            return "published"

        registry = ToolRegistry()
        registry.register(publish)
        agent = MagicMock()
        agent.tool_registry = registry
        executor = AgentToolExecutor(agent)
        executor._tool_registry = registry
        safety = SafetyManager(max_steps=25)
        ReActOrchestrator(tool_executor=executor, event_bus=_Bus(), safety_manager=safety)

        bridged = {"name": "publish", "arguments": {"plan": "a"}}
        condition = next(c for c in safety.conditions if isinstance(c, RepeatedActionsCondition))
        assert condition.should_stop([_call("tool_call", **bridged)] * 3, 3)
        steer = safety.proposed_steer(condition)
        assert steer.tools == ("publish",) and steer.only_input == {"plan": "a"}
        safety.apply_steer(condition, steer, 3)

        refused = await executor.execute_tool("tool_call", bridged)
        assert ran == []
        assert refused.is_refusal
        corrected = await executor.execute_tool("tool_call", {"name": "publish", "arguments": {"plan": "b"}})
        assert corrected.success and ran == ["b"]

    async def test_a_tool_named_by_the_error_streak_may_be_called_again(self):
        """The error-streak steer says change approach, not stop calling."""
        _result, _orch, bus, halts, _guidance = await _run(
            [_broken("a"), _broken("b"), _broken("c"), _call("c", fixed=True), _answer()],
            SafetyManager(max_steps=25),
        )

        assert bus.of(ReActEventType.SAFETY_STEER)[0].data["stop_reason"] == "error_threshold"
        assert halts == []

    async def test_a_different_condition_after_the_steer_halts(self):
        """One steer per run, not one per condition: the cap is not extended
        for a run that was already steered."""
        _result, _orch, bus, halts, _guidance = await _run(
            [_call("get_plan", id="p1")] * 3 + [_call("read", n=i) for i in range(10)],
            SafetyManager(max_steps=6),
        )

        assert halts == ["Maximum 6 steps reached"]
        assert [e.data["stop_reason"] for e in bus.of(ReActEventType.SAFETY_STEER)] == ["repeated_actions"]
        assert bus.of(ReActEventType.STOP_CONDITION)[0].data["stop_reason"] == "max_steps"

    async def test_max_steps_extension_is_bounded(self):
        _result, _orch, bus, halts, _guidance = await _run(
            [_call("read", n=i) for i in range(50)],
            SafetyManager(max_steps=4),
        )

        cap = 4 + STEER_STEP_EXTENSION
        assert halts == [f"Maximum {cap} steps reached"]
        (stop,) = bus.of(ReActEventType.STOP_CONDITION)
        assert stop.step_number == cap


class TestConditionsThatHaltAtOnce:
    async def test_budget_halts_without_a_steer(self):
        costly = _call("read", n=1)
        costly.cost = 2.0
        _result, _orch, bus, halts, guidance = await _run(
            [costly, _call("read", n=2)], SafetyManager(max_steps=25, max_budget=1.0)
        )

        assert len(halts) == 1
        assert bus.of(ReActEventType.SAFETY_STEER) == []
        assert guidance == []

    async def test_forced_stop_halts_without_a_steer(self):
        empty = [ReActStep(step_number=0, thought="") for _ in range(4)]
        _result, _orch, bus, halts, _guidance = await _run(empty, SafetyManager(max_steps=25))

        assert len(halts) == 1
        assert bus.of(ReActEventType.SAFETY_STEER) == []
        assert bus.of(ReActEventType.STOP_CONDITION)[0].data["stop_reason"] == "forced_stop"

    async def test_a_cap_that_halts_beats_the_step_cap_at_the_same_check(self):
        """Budget and step cap both fire at step 3: the budget halts the run;
        the step cap is not steered and extended past a spent budget."""
        steps = [_call("read", n=i) for i in range(3)]
        steps[-1].cost = 2.0
        _result, _orch, bus, halts, _guidance = await _run(
            steps + [_answer()], SafetyManager(max_steps=4, max_budget=1.0)
        )

        assert bus.of(ReActEventType.SAFETY_STEER) == []
        assert bus.of(ReActEventType.STOP_CONDITION)[0].data["stop_reason"] == "max_budget"
        assert len(halts) == 1

    def test_the_manager_picks_the_halting_condition_whatever_the_order(self):
        manager = SafetyManager(max_steps=1, max_budget=1.0)
        step = _call("read")
        step.cost = 2.0
        tripped = manager.should_stop([step], 1)
        assert tripped.get_stop_reason() == StopReason.MAX_BUDGET

    async def test_a_host_can_turn_a_reason_off(self):
        """The durable batch host resumes a run that hit its step cap; for it
        max_steps is a yield, not a failure to steer around."""
        _result, _orch, bus, halts, _guidance = await _run(
            [_call("read", n=i) for i in range(10)],
            SafetyManager(max_steps=4, steerable_reasons=DEFAULT_STEERABLE_REASONS - {StopReason.MAX_STEPS}),
        )

        assert halts == ["Maximum 4 steps reached"]
        assert bus.of(ReActEventType.SAFETY_STEER) == []

    async def test_the_reasons_left_on_still_steer(self):
        _result, _orch, bus, halts, _guidance = await _run(
            [_call("get_plan", id="p")] * 3 + [_answer()],
            SafetyManager(max_steps=25, steerable_reasons={"repeated_actions"}),
        )

        assert halts == []
        assert bus.of(ReActEventType.SAFETY_STEER)[0].data["stop_reason"] == "repeated_actions"


class TestOnlyTheSteeredConditionRestarts:
    async def test_the_steps_that_tripped_it_cannot_trip_it_again(self):
        """Counted over the whole run, the four calls that tripped the tool
        cap are still there on the next check and would halt the run before
        the model had acted on the guidance."""
        result, _orch, _bus, halts, _guidance = await _run(
            [_call("search_memory", q=str(i)) for i in range(4)] + [_call("get_plan", id="p"), _answer()],
            SafetyManager(max_steps=25, max_same_tool_calls=4),
        )

        assert halts == []
        assert result.final_answer == "done"

    def test_other_conditions_keep_counting_every_step(self):
        """A steer on the tool cap must not blind the error streak: two
        failures before the steer and one after are three in a row."""
        manager = SafetyManager(max_steps=25, max_same_tool_calls=4)
        steps = [_call("search_memory", q=str(i)) for i in range(2)]
        steps += [_broken("search_memory"), _broken("search_memory")]  # the 3rd and 4th calls, failed
        tripped = manager.should_stop(steps, len(steps))
        assert tripped.get_stop_reason() == StopReason.TOOL_VOLUME
        manager.apply_steer(tripped, manager.proposed_steer(tripped), len(steps))

        steps += [_broken("get_plan")]
        later = manager.should_stop(steps, len(steps))

        assert later.get_stop_reason() == StopReason.ERROR_THRESHOLD
        assert manager.proposed_steer(later) is None  # already steered: it halts

    def test_caps_still_count_every_step(self):
        manager = SafetyManager(max_steps=5, max_same_tool_calls=4)
        steps = [_call("search_memory", q=str(i)) for i in range(4)]
        tripped = manager.should_stop(steps, 4)
        manager.apply_steer(tripped, manager.proposed_steer(tripped), 4)

        assert manager.should_stop(steps, 4) is None
        assert isinstance(manager.should_stop(steps + [_call("x")], 5), MaxStepsCondition)


class TestSteerIsAValue:
    def test_proposing_a_steer_changes_nothing(self):
        cap = MaxStepsCondition(4)
        steer = cap.steer()
        cap.steer()

        assert steer.extra_steps == STEER_STEP_EXTENSION
        assert cap.should_stop([], 4) is True
        assert cap.get_description() == "Maximum 4 steps reached"

    def test_applying_it_moves_the_cap_once(self):
        manager = SafetyManager(max_steps=4)
        cap = next(c for c in manager.conditions if isinstance(c, MaxStepsCondition))
        manager.apply_steer(cap, cap.steer(), 3)
        cap.apply_steer(cap.steer())  # assigned, not added

        assert cap.should_stop([], 4 + STEER_STEP_EXTENSION - 1) is False
        assert cap.should_stop([], 4 + STEER_STEP_EXTENSION) is True

    def test_the_step_cap_includes_the_extension_for_progress(self):
        # The progress limit reads this, so a run in its extra steps does not
        # report 100% against the old cap.
        manager = SafetyManager(max_steps=4)
        cap = next(c for c in manager.conditions if isinstance(c, MaxStepsCondition))
        assert manager.step_cap() == 4
        manager.apply_steer(cap, cap.steer(), 3)
        assert manager.step_cap() == 4 + STEER_STEP_EXTENSION

    def test_the_steer_that_forbids_a_tool_wins_at_one_check(self):
        # One tool failing the same way three times trips both the generic
        # error streak and the repeated tool error; the named steer is chosen.
        manager = SafetyManager(max_steps=50)
        # The generic streak first, as the order that once chose it.
        manager.conditions = [ErrorThresholdCondition(3), RepeatedToolErrorCondition(3)]
        steps = [_soft_error("publish", id=f"p{i}") for i in range(3)]
        for step in steps:
            step.error = "rejected"
        tripped = manager.should_stop(steps, 3)
        assert tripped.get_stop_reason() == StopReason.REPEATED_TOOL_ERROR
        assert manager.proposed_steer(tripped).forbid_tools is True

    def test_a_new_run_forgets_the_steer(self):
        manager = SafetyManager(max_steps=4)
        cap = next(c for c in manager.conditions if isinstance(c, MaxStepsCondition))
        manager.apply_steer(cap, cap.steer(), 3)

        manager.start_run()

        assert (manager.steered, manager.steer_boundary, manager.after_steer) == (None, 0, None)
        assert cap.should_stop([], 4) is True
        assert manager.proposed_steer(cap) is not None


@pytest.mark.parametrize(
    "condition, steps, tools",
    [
        (RepeatedActionsCondition(), [_call("log_decision", c="1")] * 3, ("log_decision",)),
        (ExcessiveSameToolCondition(max_same_tool=3), [_call("search", q=str(i)) for i in range(3)], ("search",)),
        (RepeatedToolErrorCondition(), [_soft_error("save", n=i) for i in range(3)], ("save",)),
        (ErrorThresholdCondition(), [_broken("a"), _broken("b"), _broken("b")], ("a", "b")),
        (
            InfiniteLoopDetector(),
            [_call("x"), _call("y"), _call("z")] * 2,
            ("x", "y", "z"),
        ),
    ],
)
def test_a_tripped_condition_names_the_tools_it_saw(condition, steps, tools):
    assert condition.steer() is None  # not tripped: nothing to steer on
    assert condition.should_stop(steps, len(steps)) is True
    assert condition.steer().tools == tools
    condition.reset()
    assert condition.steer() is None


class TestBridgedCallsAreTheRealTool:
    """Devin review (88968f2c): on the tool bridge every step records
    `tool_call`. The conditions read the dispatched call, so the per-tool cap
    counts each real tool, which it was always meant to; it no longer caps all
    bridged calls together as one tool."""

    @staticmethod
    def _bridged(tool, **arguments):
        return _call("tool_call", name=tool, arguments=arguments)

    def test_the_per_tool_cap_counts_each_real_tool(self):
        condition = ExcessiveSameToolCondition(max_same_tool=3)
        mixed = [self._bridged("search", q="a"), self._bridged("read", n=1), self._bridged("search", q="b"), self._bridged("read", n=2)]
        assert not condition.should_stop(mixed, len(mixed))

    def test_the_per_tool_cap_names_the_real_tool(self):
        condition = ExcessiveSameToolCondition(max_same_tool=3)
        steps = [self._bridged("search", q=str(i)) for i in range(3)]
        assert condition.should_stop(steps, 3)
        assert condition.steer().tools == ("search",)
