"""Contract tests for Anthropic model capabilities and resolution.

Both classes here pin a defect that a *second model in an existing family*
makes reachable, which is why they exist as tests rather than comments: neither
failure raises anything. One resolves a model to the wrong catalog entry and
bills against it; the other reports thinking as off on a model that always
thinks, so the caller's `max_tokens` is silently shared with a thinking block.
"""

import pytest

from tests.utils.assertions import assert_output_cap_map_matches_catalog

from miiflow_agent.models.anthropic import (
    ANTHROPIC_MODELS,
    ANTHROPIC_PARAMETERS,
    _resolve_model_name,
    effort_levels,
    prompt_length_multiplier,
    supports_structured_outputs,
    supports_temperature,
    supports_thinking,
    thinking_disable_param,
    thinks_by_default,
)


class TestFableResolutionIsNotShadowedByItsPredecessor:
    """`claude-fable-5` is a substring of every Fable 5.1 identifier."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-fable-5.1",
            "claude-fable-5-1",
            "anthropic.claude-fable-5-1",
            "us.anthropic.claude-fable-5-1",
        ],
    )
    def test_every_spelling_resolves_to_fable_51(self, spelling):
        # The third resolution tier is a substring match over the catalog in
        # insertion order, so Fable 5.1 must be entered first. Reversed, the
        # Bedrock and Vertex spellings resolve to Fable 5 and bill cache reads
        # at 4x the real rate — with no error anywhere.
        assert _resolve_model_name(spelling) == "claude-fable-5.1"

    @pytest.mark.parametrize(
        "spelling", ["claude-fable-5", "anthropic.claude-fable-5"]
    )
    def test_fable_5_still_resolves_to_itself(self, spelling):
        assert _resolve_model_name(spelling) == "claude-fable-5"

    def test_fable_51_is_ordered_before_fable_5(self):
        # The property the resolution above depends on, asserted directly so a
        # reordering fails here rather than as a mispriced request.
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-fable-5.1") < keys.index("claude-fable-5")


class TestFable51Contract:
    def test_cache_reads_bill_at_the_reduced_rate(self):
        # 2.5% of input, not the 10% every other Claude model charges. This is
        # the entire point of the 5.1 release.
        config = ANTHROPIC_MODELS["claude-fable-5.1"]
        assert config.cache_read_cost_hint == 0.25
        assert config.input_cost_hint == 10.0
        assert config.output_cost_hint == 50.0
        assert ANTHROPIC_MODELS["claude-fable-5"].cache_read_cost_hint == 1.0

    def test_thinking_is_on_and_cannot_be_turned_off(self):
        # The check this replaces was `name == "claude-fable-5"`, which answered
        # False here. A caller told thinking is off budgets max_tokens for text
        # alone and gets stop_reason=max_tokens with no text at all.
        assert thinks_by_default("claude-fable-5.1")
        assert thinks_by_default("claude-fable-5")
        assert thinking_disable_param("claude-fable-5.1") is None

    def test_structured_outputs_stay_native(self):
        # The tool-based JSON fallback forces `tool_choice`, and forced tool use
        # returns an error on this model — so declaring False here would make
        # every schema request fail rather than merely loosen the schema.
        assert supports_structured_outputs("claude-fable-5.1")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-fable-5.1")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-fable-5.1") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )


class TestFable52ResolutionIsNotShadowedByItsPredecessors:
    """`claude-fable-5` is a substring of every Fable 5.2 identifier too."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-fable-5.2",
            "claude-fable-5-2",
            "anthropic.claude-fable-5-2",
            # Bedrock publishes this model with a `global.` prefix, which no
            # other Claude model here carries. It must still resolve.
            "global.anthropic.claude-fable-5-2",
        ],
    )
    def test_every_spelling_resolves_to_fable_52(self, spelling):
        assert _resolve_model_name(spelling) == "claude-fable-5.2"

    def test_fable_52_is_ordered_before_fable_5(self):
        # The substring tier walks the catalog in insertion order, so plain
        # Fable 5 must come last of the three or it swallows both newer ids and
        # bills them at $10/$50 with 10% cache reads.
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-fable-5.2") < keys.index("claude-fable-5")

    def test_fable_52_and_51_do_not_shadow_each_other(self):
        # Neither id is a substring of the other, so their relative order is
        # free — asserted so a future reorder is not "fixed" by swapping them
        # under the mistaken belief that it matters.
        assert _resolve_model_name("claude-fable-5-1") == "claude-fable-5.1"
        assert _resolve_model_name("claude-fable-5-2") == "claude-fable-5.2"


class TestFable52Contract:
    def test_it_undercuts_fable_51_on_every_column(self):
        # The unusual part of this release: a new top-tier model that is
        # CHEAPER than the one it replaces, on all four published rates. A
        # regression that copied Fable 5.1's numbers across would over-bill
        # every request, so each is pinned against its predecessor.
        new = ANTHROPIC_MODELS["claude-fable-5.2"]
        old = ANTHROPIC_MODELS["claude-fable-5.1"]
        assert (new.input_cost_hint, new.output_cost_hint) == (8.0, 40.0)
        assert (new.cache_read_cost_hint, new.cache_write_cost_hint) == (0.20, 10.0)
        for field in (
            "input_cost_hint",
            "output_cost_hint",
            "cache_read_cost_hint",
            "cache_write_cost_hint",
        ):
            assert getattr(new, field) < getattr(old, field), field

    def test_cache_reads_are_the_cheapest_tier(self):
        # 2.5% of input, the Fable/Mythos tier. Opus 5.5 and Sonnet 5.5 read at
        # 5% and everything else at 10%.
        config = ANTHROPIC_MODELS["claude-fable-5.2"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.025
        )

    def test_thinking_is_on_and_cannot_be_turned_off(self):
        # Always-on adaptive thinking per the model page. Omitting it from
        # _THINKING_ON_BY_DEFAULT_LOCKED would tell callers thinking can be
        # disabled, and they would budget max_tokens for text alone.
        assert thinks_by_default("claude-fable-5.2")
        assert thinking_disable_param("claude-fable-5.2") is None

    def test_structured_outputs_stay_native(self):
        # Forced tool use is a 400 here, and the tool-based JSON fallback
        # forces `tool_choice` — so False would fail every schema request
        # rather than merely loosen the schema.
        assert supports_structured_outputs("claude-fable-5.2")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-fable-5.2")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-fable-5.2") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    def test_window_and_output_match_the_current_lineup(self):
        config = ANTHROPIC_MODELS["claude-fable-5.2"]
        assert config.maximum_context_tokens == 1_000_000
        assert config.maximum_output_tokens == 128_000
        assert config.token_param_name == "max_tokens"


class TestOpus56ResolutionIsNotShadowedByItsPredecessors:
    """`claude-opus-5` is a substring of every Opus 5.6 identifier too."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-opus-5.6",
            "claude-opus-5-6",
            "anthropic.claude-opus-5-6",
            # The shape Anthropic actually publishes for Bedrock: the `global.`
            # dynamic-routing prefix, which Fable 5.2 introduced and the
            # December 21, 2026 pair now shares.
            "global.anthropic.claude-opus-5-6",
        ],
    )
    def test_every_spelling_resolves_to_opus_56(self, spelling):
        assert _resolve_model_name(spelling) == "claude-opus-5.6"

    def test_opus_56_is_ordered_before_opus_5(self):
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-opus-5.6") < keys.index("claude-opus-5")

    def test_the_two_opus_5_x_ids_do_not_shadow_each_other(self):
        # "claude-opus-5-5" is not a substring of "claude-opus-5-6", so unlike
        # the `-5` collision above this pair needs no ordering between them.
        # Asserted so a future reorder is not "fixed" by swapping them.
        assert _resolve_model_name("claude-opus-5-5") == "claude-opus-5.5"
        assert _resolve_model_name("claude-opus-5-6") == "claude-opus-5.6"


class TestOpus56Contract:
    def test_every_rate_matches_opus_55_exactly(self):
        # THE DISTINGUISHING FACT OF THIS RELEASE, and the reason an audit that
        # only diffs rate tables would call it a no-op: Opus 5.6 is a capability
        # upgrade at IDENTICAL prices. Every previous generation step in this
        # catalog moved at least one number, so the natural assumption — newer
        # costs more, or newer costs less — is wrong in both directions here.
        new = ANTHROPIC_MODELS["claude-opus-5.6"]
        old = ANTHROPIC_MODELS["claude-opus-5.5"]
        for field in (
            "input_cost_hint",
            "output_cost_hint",
            "cache_read_cost_hint",
            "cache_write_cost_hint",
        ):
            assert getattr(new, field) == getattr(old, field), field
        assert (new.input_cost_hint, new.output_cost_hint) == (4.0, 20.0)
        assert new.cache_read_cost_hint == 0.20

    def test_cache_reads_are_the_five_percent_tier(self):
        config = ANTHROPIC_MODELS["claude-opus-5.6"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.05
        )

    def test_thinking_is_on_and_cannot_be_turned_off_at_any_effort(self):
        assert thinks_by_default("claude-opus-5.6")
        for effort in (None, "low", "medium", "high", "xhigh", "max"):
            assert thinking_disable_param("claude-opus-5.6", effort) is None

    def test_manual_extended_thinking_is_not_offered(self):
        # `budget_tokens` is a 400, so the UI parameter must not list it.
        assert not supports_thinking("claude-opus-5.6")

    def test_structured_outputs_stay_native(self):
        # Forced tool use returns a 400, so the forced-`tool_choice` JSON
        # fallback would fail every schema request rather than loosen it.
        assert supports_structured_outputs("claude-opus-5.6")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-opus-5.6")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-opus-5.6") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    def test_window_and_output_cap(self):
        config = ANTHROPIC_MODELS["claude-opus-5.6"]
        assert config.maximum_context_tokens == 1_000_000
        assert config.maximum_output_tokens == 128_000
        assert config.token_param_name == "max_tokens"

    def test_pricing_is_not_prompt_length_tiered(self):
        # Haiku 5.5 is still the only tiered model; a 500K-token prompt here
        # bills at the same rate as a short one.
        assert prompt_length_multiplier("claude-opus-5.6", 500_000) == 1.0


class TestSonnet56ResolutionIsNotShadowedByItsPredecessors:
    """`claude-sonnet-5` is a substring of every Sonnet 5.6 identifier too."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-sonnet-5.6",
            "claude-sonnet-5-6",
            "anthropic.claude-sonnet-5-6",
            "global.anthropic.claude-sonnet-5-6",
        ],
    )
    def test_every_spelling_resolves_to_sonnet_56(self, spelling):
        # Reversed, this is the worst mis-resolution in the file: a Sonnet 5.6
        # request that lands on Sonnet 5 is handed `{"type": "disabled"}` to
        # turn thinking off, and Sonnet 5.6 rejects EVERY off switch, so the
        # request fails outright rather than merely costing the wrong amount.
        assert _resolve_model_name(spelling) == "claude-sonnet-5.6"

    def test_sonnet_56_is_ordered_before_sonnet_5(self):
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-sonnet-5.6") < keys.index("claude-sonnet-5")

    def test_the_two_sonnet_5_x_ids_do_not_shadow_each_other(self):
        assert _resolve_model_name("claude-sonnet-5-5") == "claude-sonnet-5.5"
        assert _resolve_model_name("claude-sonnet-5-6") == "claude-sonnet-5.6"


class TestSonnet56Contract:
    def test_every_rate_matches_sonnet_55_exactly(self):
        new = ANTHROPIC_MODELS["claude-sonnet-5.6"]
        old = ANTHROPIC_MODELS["claude-sonnet-5.5"]
        for field in (
            "input_cost_hint",
            "output_cost_hint",
            "cache_read_cost_hint",
            "cache_write_cost_hint",
        ):
            assert getattr(new, field) == getattr(old, field), field
        assert (new.input_cost_hint, new.output_cost_hint) == (2.0, 10.0)
        assert new.cache_read_cost_hint == 0.1

    def test_cache_reads_are_the_five_percent_tier(self):
        config = ANTHROPIC_MODELS["claude-sonnet-5.6"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.05
        )

    def test_thinking_cannot_be_turned_off_by_any_spelling(self):
        # THE REGRESSION THIS WHOLE CLASS EXISTS FOR. Sonnet 5.5 is the only
        # model in this catalog whose thinking-off switch is a RENAMED one —
        # `{"type": "between_tools"}` rather than `{"type": "disabled"}`, which
        # Opus 5, Sonnet 5 and Haiku 5.5 still take.
        # Sonnet 5.6 400s on it ("thinking.type.between_tools is not supported
        # for this model") exactly as it does on "disabled", so it belongs in
        # `_THINKING_ON_BY_DEFAULT_LOCKED` with the Fable line and NOT beside
        # its own predecessor. Anyone grouping the catalog by family would put
        # it in `_THINKING_OFF_VIA_BETWEEN_TOOLS` and hand callers a parameter
        # the model refuses, so assert the whole effort range, and assert that
        # Sonnet 5.5 still DOES have the switch so the two cannot drift
        # together.
        assert thinks_by_default("claude-sonnet-5.6")
        for effort in (None, "low", "medium", "high", "xhigh", "max"):
            assert thinking_disable_param("claude-sonnet-5.6", effort) is None
        assert thinking_disable_param("claude-sonnet-5.5", "low") == {
            "type": "between_tools"
        }

    def test_manual_extended_thinking_is_not_offered(self):
        assert not supports_thinking("claude-sonnet-5.6")

    def test_structured_outputs_stay_native(self):
        assert supports_structured_outputs("claude-sonnet-5.6")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-sonnet-5.6")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-sonnet-5.6") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    def test_window_and_output_cap(self):
        config = ANTHROPIC_MODELS["claude-sonnet-5.6"]
        assert config.maximum_context_tokens == 1_000_000
        assert config.maximum_output_tokens == 128_000
        assert config.token_param_name == "max_tokens"


class TestOpus55ResolutionIsNotShadowedByItsPredecessor:
    """`claude-opus-5` is a substring of every Opus 5.5 identifier."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-opus-5.5",
            "claude-opus-5-5",
            "anthropic.claude-opus-5-5",
            "us.anthropic.claude-opus-5-5",
        ],
    )
    def test_every_spelling_resolves_to_opus_55(self, spelling):
        # Same trap as Fable 5.1 above, one tier down. Reversed, an Opus 5.5
        # request bills at Opus 5's $5/$25 and, worse, is told thinking can be
        # disabled — which Opus 5.5 rejects with a 400 at every effort level.
        assert _resolve_model_name(spelling) == "claude-opus-5.5"

    @pytest.mark.parametrize(
        "spelling", ["claude-opus-5", "anthropic.claude-opus-5"]
    )
    def test_opus_5_still_resolves_to_itself(self, spelling):
        assert _resolve_model_name(spelling) == "claude-opus-5"

    def test_opus_55_is_ordered_before_opus_5(self):
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-opus-5.5") < keys.index("claude-opus-5")


class TestOpus55Contract:
    def test_cache_reads_bill_at_the_reduced_rate(self):
        # 5% of input, between Fable 5.1's 2.5% and the 10% every other Claude
        # model charges.
        config = ANTHROPIC_MODELS["claude-opus-5.5"]
        assert config.cache_read_cost_hint == 0.20
        assert config.input_cost_hint == 4.0
        assert config.output_cost_hint == 20.0
        assert ANTHROPIC_MODELS["claude-opus-5"].cache_read_cost_hint == 0.5

    def test_thinking_is_on_and_cannot_be_turned_off_at_any_effort(self):
        # The difference from Opus 5, and the one that 400s: Opus 5 accepts
        # "disabled" below xhigh, Opus 5.5 at no level at all.
        assert thinks_by_default("claude-opus-5.5")
        for effort in (None, "low", "medium", "high", "xhigh", "max"):
            assert thinking_disable_param("claude-opus-5.5", effort) is None
        assert thinking_disable_param("claude-opus-5", "low") == {"type": "disabled"}

    def test_structured_outputs_stay_native(self):
        # Forced tool use returns an error here, so the forced-`tool_choice`
        # JSON fallback would fail every schema request rather than loosen it.
        assert supports_structured_outputs("claude-opus-5.5")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-opus-5.5")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-opus-5.5") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )


class TestSonnet55ResolutionIsNotShadowedByItsPredecessor:
    """`claude-sonnet-5` is a substring of every Sonnet 5.5 identifier."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-sonnet-5.5",
            "claude-sonnet-5-5",
            "anthropic.claude-sonnet-5-5",
            "us.anthropic.claude-sonnet-5-5",
        ],
    )
    def test_every_spelling_resolves_to_sonnet_55(self, spelling):
        # The third trap of this shape in one catalog. Reversed, a Sonnet 5.5
        # request resolves to Sonnet 5 and is handed `{"type": "disabled"}` to
        # turn thinking off — which Sonnet 5.5 rejects with a 400, so the whole
        # request fails rather than merely costing the wrong amount.
        assert _resolve_model_name(spelling) == "claude-sonnet-5.5"

    @pytest.mark.parametrize(
        "spelling", ["claude-sonnet-5", "anthropic.claude-sonnet-5"]
    )
    def test_sonnet_5_still_resolves_to_itself(self, spelling):
        assert _resolve_model_name(spelling) == "claude-sonnet-5"

    def test_sonnet_55_is_ordered_before_sonnet_5(self):
        keys = list(ANTHROPIC_MODELS)
        assert keys.index("claude-sonnet-5.5") < keys.index("claude-sonnet-5")


class TestSonnet55Contract:
    def test_base_rates_match_sonnet_5_but_cache_reads_are_half(self):
        # Sonnet 5.5 launched matching Sonnet 5 on every rate — the gain was
        # speed and fewer tool calls, not a cheaper rate card — and a "newer
        # must cost more" assumption here would overbill every request. The
        # base rates still match. Cache reads no longer do: Anthropic cut them
        # from $0.20 to $0.10 per 1M on October 7, 2026 (0.05x input, the tier
        # Opus 5.5 is on), leaving writes and the base rates untouched. Pinning
        # the old $0.20 here is what kept the catalog overbilling cache reads at
        # twice the published rate, so assert BOTH halves of the comparison.
        config = ANTHROPIC_MODELS["claude-sonnet-5.5"]
        sonnet_5 = ANTHROPIC_MODELS["claude-sonnet-5"]
        assert config.input_cost_hint == sonnet_5.input_cost_hint == 2.0
        assert config.output_cost_hint == sonnet_5.output_cost_hint == 10.0
        assert config.cache_write_cost_hint == sonnet_5.cache_write_cost_hint == 2.5
        assert config.cache_read_cost_hint == 0.1
        assert sonnet_5.cache_read_cost_hint == 0.2
        # 0.05x input, not the 0.1x the rest of the line outside Fable pays.
        assert config.cache_read_cost_hint == config.input_cost_hint * 0.05

    def test_thinking_is_off_via_between_tools_not_disabled(self):
        # The breaking change from Sonnet 5, and the one that 400s: "disabled"
        # is rejected outright and `between_tools` replaces it. Returning
        # Sonnet 5's value here fails every request that asks for a cheap
        # text-only completion.
        assert thinks_by_default("claude-sonnet-5.5")
        for effort in (None, "low", "medium", "high"):
            assert thinking_disable_param("claude-sonnet-5.5", effort) == {
                "type": "between_tools"
            }

    def test_between_tools_is_withheld_at_the_top_two_efforts(self):
        # `between_tools` at xhigh or max is itself a 400, so at those levels
        # there is no off switch at all and the caller must budget max_tokens
        # for a thinking block it cannot suppress.
        for effort in ("xhigh", "max"):
            assert thinking_disable_param("claude-sonnet-5.5", effort) is None

    def test_between_tools_is_sent_bare(self):
        # `display`, `budget_tokens` or `block_binding` alongside it is a 400,
        # so the returned dict must stay single-keyed.
        assert thinking_disable_param("claude-sonnet-5.5", "medium") == {
            "type": "between_tools"
        }

    def test_manual_thinking_budgets_are_refused(self):
        # `thinking: {"type": "enabled", "budget_tokens": N}` is a 400 here, so
        # the model must stay out of the extended-thinking parameter's
        # supported list.
        assert not supports_thinking("claude-sonnet-5.5")

    def test_structured_outputs_stay_native(self):
        # Forced tool use returns an error here as it does on Opus 5.5, so the
        # forced-`tool_choice` JSON fallback would fail every schema request.
        assert supports_structured_outputs("claude-sonnet-5.5")

    def test_sampling_parameters_are_refused(self):
        assert not supports_temperature("claude-sonnet-5.5")

    def test_all_five_effort_levels_are_accepted(self):
        assert effort_levels("claude-sonnet-5.5") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )


class TestHaiku55Contract:
    """Haiku 5.5 is the first Haiku on the modern contract, and almost nothing
    Haiku 4.5 code does carries over. Every assertion here is a 400 or a
    mispriced request if it regresses.
    """

    def test_prompt_prices_are_the_under_100k_tier(self):
        # The hints are the UNDER-threshold tier on the only prompt-length
        # tiered model in the catalog. Pinned so an audit that "simplifies"
        # them to the over-100K figures (or splits the difference) fails here
        # rather than over-charging every short request fivefold.
        config = ANTHROPIC_MODELS["claude-haiku-5.5"]
        assert config.input_cost_hint == 0.10
        assert config.output_cost_hint == 0.50
        assert config.cache_read_cost_hint == 0.01
        assert config.cache_write_cost_hint == 0.125

    def test_a_long_prompt_bills_five_times_the_hints(self):
        # The tier the flat hints cannot express. Without this multiplier a
        # long-prompt Haiku 5.5 workload is under-charged by 5x, and
        # FINANCE_CACHE_AWARE_LLM_COST has defaulted ON since 2026-08-24, so
        # that is real money rather than a discarded computation.
        assert prompt_length_multiplier("claude-haiku-5-5", 100_000) == 1.0
        assert prompt_length_multiplier("claude-haiku-5-5", 100_001) == 5.0
        assert prompt_length_multiplier("claude-haiku-5-5", 1_000_000) == 5.0

    def test_an_unknown_prompt_size_bills_the_cheaper_tier(self):
        # Not a guess upward: the hints already ARE the under-threshold tier,
        # so None must leave billing exactly as it was before the tier existed.
        assert prompt_length_multiplier("claude-haiku-5-5", None) == 1.0
        assert prompt_length_multiplier("claude-haiku-5-5", 0) == 1.0

    def test_no_other_model_is_prompt_length_tiered(self):
        # The multiplier must never leak onto a flat-priced model: applying 5x
        # to Fable 5.1 would bill $50/MTok input. Haiku 5.5 is deliberately the
        # only member, so a new entry has to opt in explicitly.
        for name in ANTHROPIC_MODELS:
            if name == "claude-haiku-5.5":
                continue
            assert prompt_length_multiplier(name, 1_000_000) == 1.0

    def test_it_is_a_1m_context_model_not_a_200k_one(self):
        # The jump that changes compaction behaviour: `context_window_ceiling`
        # in the server returns None for a 200K model and a real ceiling for a
        # 1M one, so getting this wrong moves when a Haiku run compacts.
        config = ANTHROPIC_MODELS["claude-haiku-5.5"]
        assert config.maximum_context_tokens == 1_000_000
        assert config.maximum_output_tokens == 128_000

    def test_thinking_is_on_by_default_unlike_haiku_45(self):
        # Haiku 4.5 did not think unless asked; this does. A caller that still
        # assumes the 4.5 default budgets `max_tokens` for text alone and gets
        # `stop_reason=max_tokens` with no text at all.
        assert thinks_by_default("claude-haiku-5-5")
        assert not thinks_by_default("claude-haiku-4-5-20251001")

    def test_thinking_is_disabled_the_opus_5_way_not_the_sonnet_55_way(self):
        # Three different off switches now exist in this catalog. Haiku 5.5
        # takes plain "disabled" at effort <= high and rejects it above, which
        # is Opus 5's gate and NOT Sonnet 5.5's `between_tools`.
        for effort in (None, "low", "medium", "high"):
            assert thinking_disable_param("claude-haiku-5-5", effort) == {
                "type": "disabled"
            }
        for effort in ("xhigh", "max"):
            assert thinking_disable_param("claude-haiku-5-5", effort) is None

    def test_manual_thinking_budgets_are_refused(self):
        # `budget_tokens` was the ONLY way to think on Haiku 4.5 and is a 400
        # here, so the tier now straddles the extended-thinking parameter.
        assert not supports_thinking("claude-haiku-5-5")
        assert supports_thinking("claude-haiku-4-5-20251001")

    def test_effort_is_accepted_where_haiku_45_rejected_it(self):
        # Haiku 4.5 is now the only model in the catalog that 400s on effort,
        # so "the Haiku tier cannot take effort" must not be derived from the
        # tier name.
        assert effort_levels("claude-haiku-5-5") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )
        assert effort_levels("claude-haiku-4-5-20251001") == ()

    def test_sampling_parameters_are_refused(self):
        # Non-default temperature/top_p/top_k are a 400 here and accepted on
        # 4.5, so the exclusion list must split the tier.
        assert not supports_temperature("claude-haiku-5-5")
        assert supports_temperature("claude-haiku-4-5-20251001")

    def test_structured_outputs_stay_native(self):
        # True on the Claude API. Flipping it would route every schema request
        # through the forced-`json_tool` fallback — which this model does
        # accept, unlike Opus 5.5 and Sonnet 5.5, so the failure would be a
        # silent quality regression rather than an error.
        assert supports_structured_outputs("claude-haiku-5-5")

    @pytest.mark.parametrize(
        "spelling",
        [
            "claude-haiku-5.5",
            "claude-haiku-5-5",
            "anthropic.claude-haiku-5-5",
            "us.anthropic.claude-haiku-5-5",
        ],
    )
    def test_every_spelling_resolves_to_haiku_55(self, spelling):
        assert _resolve_model_name(spelling) == "claude-haiku-5.5"

    def test_haiku_45_is_not_shadowed_by_its_successor(self):
        # The reverse of the Fable/Opus/Sonnet trap: here the two identifiers
        # share no substring ("claude-haiku-4-5-20251001" vs
        # "claude-haiku-5-5"), so order does not matter — asserted so that a
        # future audit shortening the 4.5 identifier to `claude-haiku-4-5`
        # cannot quietly make "claude-haiku-5" ambiguous.
        assert _resolve_model_name("claude-haiku-4-5-20251001") == "claude-haiku-4.5"
        assert _resolve_model_name("us.anthropic.claude-haiku-4-5-20251001-v1:0") == (
            "claude-haiku-4.5"
        )


class TestSamplingParametersAgainstTheSdkPin:
    """`supports_temperature=True` is only correct on API version 2023-06-01.

    API version 2026-10-21 (October 21, 2026) removes `temperature`, `top_p`
    and `top_k` outright: every model 400s on any of the three, including at
    the default value. An Anthropic SDK sends the API version that was current
    when its major version shipped, so what decides which rule applies here is
    the `anthropic` pin in pyproject.toml — 0.x means 2023-06-01, and the
    per-model rule below is right; 2.x means 2026-10-21, and it is wrong for
    every model at once.

    Neither failure raises at import. On 2.x the catalog would keep reporting
    temperature as supported, `anthropic_client.py` would keep sending it for
    the three models below (including the `temperature = 1` it sets for
    extended thinking), and every one of those requests would 400 at runtime.
    """

    # The models still declaring supports_temperature=True, i.e. the ones that
    # honour a non-default temperature under 2023-06-01.
    PRE_4_7_MODELS = ("claude-opus-4.6", "claude-sonnet-4.6", "claude-haiku-4.5")

    def test_the_sdk_pin_still_selects_the_api_version_these_flags_assume(self):
        # Asked as "does the declared constraint admit 2.0.0?" rather than by
        # pattern-matching the bound, so the tripwire fires on the thing that
        # matters and stays quiet for any equivalent spelling of a safe pin
        # (`<0.126.0`, `<=0.125.0`, `<2`, `^0.120.2`, a table-form version).
        import pathlib
        import re

        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        pyproject = (
            pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"
        ).read_text(encoding="utf-8")
        # Inline (`anthropic = "..."`) or table (`anthropic = {version = "..."}`).
        pin = re.search(
            r'^anthropic = (?:"([^"]+)"|\{[^}]*?version = "([^"]+)")',
            pyproject,
            re.MULTILINE,
        )
        assert pin, "anthropic pin not found in pyproject.toml"
        constraint = pin.group(1) or pin.group(2)

        # Poetry's `^`/`~` are not PEP 440; expand them to the equivalent range.
        parts = []
        for clause in (c.strip() for c in constraint.split(",")):
            if clause.startswith(("^", "~")):
                base = Version(clause.lstrip("^~"))
                if clause.startswith("^") and base.major == 0:
                    cap = f"0.{base.minor + 1}.0"
                elif clause.startswith("^"):
                    cap = f"{base.major + 1}.0.0"
                else:
                    cap = f"{base.major}.{base.minor + 1}.0"
                parts += [f">={base}", f"<{cap}"]
            else:
                parts.append(clause)

        # Raising the pin to admit 2.x moves the SDK onto API version
        # 2026-10-21, where the three parameters are gone for EVERY model.
        # Doing that requires setting supports_temperature=False on
        # PRE_4_7_MODELS and stopping anthropic_client.py sending `temperature`
        # at all (including the `temperature = 1` it sets for extended
        # thinking), in the same change.
        # Probe a spread of 2.x-and-later releases, not just 2.0.0: a pin like
        # `^2.1.0` excludes 2.0.0 while admitting 2.1.0, and is just as unsafe.
        spec = SpecifierSet(",".join(parts))
        admitted = [
            v
            for v in ("2.0.0", "2.1.0", "2.99.99", "3.0.0", "4.0.0", "99.0.0")
            if spec.contains(v)
        ]
        assert not admitted, (
            f"the anthropic SDK pin ({constraint!r}) admits {admitted[0]}, and "
            "any 2.x-or-later SDK sends API version 2026-10-21, where "
            "temperature/top_p/top_k are removed for every model. Set "
            "supports_temperature=False on "
            + ", ".join(self.PRE_4_7_MODELS)
            + " and stop sending the parameter before raising this pin."
        )

    @pytest.mark.parametrize("model", PRE_4_7_MODELS)
    def test_pre_4_7_models_still_accept_a_temperature(self, model):
        assert supports_temperature(model) is True, model

    @pytest.mark.parametrize(
        "model",
        [
            "claude-fable-5.2",
            "claude-fable-5.1",
            "claude-fable-5",
            "claude-opus-5.5",
            "claude-opus-5",
            "claude-opus-4.8",
            "claude-opus-4.7",
            "claude-sonnet-5.5",
            "claude-sonnet-5",
            "claude-haiku-5.5",
        ],
    )
    def test_4_7_and_later_refuse_a_temperature_on_every_api_version(self, model):
        # These 400 on a non-default value under 2023-06-01 and on any value
        # under 2026-10-21, so this half of the contract is version-independent.
        assert supports_temperature(model) is False, model


def test_max_tokens_map_covers_every_catalogued_model():
    """This map is the worst instance in the package: `default` is 8192 while
    every entry except Haiku 4.5 declares 128000, so a model added to
    `ANTHROPIC_MODELS` without a key here is capped about 120K short. The
    shared helper carries the rest of the reasoning.
    """
    assert_output_cap_map_matches_catalog(
        ANTHROPIC_MODELS, ANTHROPIC_PARAMETERS, "max_tokens"
    )
