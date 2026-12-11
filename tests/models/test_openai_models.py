"""Contract tests for OpenAI model capabilities, parameters, and pricing."""

import pytest

from tests.utils.assertions import assert_output_cap_map_matches_catalog

from miiflow_agent.models.openai import (
    OPENAI_MODELS,
    OPENAI_PARAMETERS,
    get_long_context_pricing_multipliers,
    get_parameters_for_model,
    get_token_param_name,
    is_gpt6_model,
    reasoning_effort_levels,
    supports_json_mode,
    supports_temperature,
    tools_require_responses_api,
    unsupported_request_params,
)


def _parameter(model: str, field_name: str):
    return next(
        parameter
        for parameter in get_parameters_for_model(model)
        if parameter.field_name == field_name
    )


def _parameter_names(model: str) -> set[str]:
    return {parameter.field_name for parameter in get_parameters_for_model(model)}


def test_gpt56_pro_is_a_mode_not_a_model_slug():
    assert "gpt-5.6-sol-pro" not in OPENAI_MODELS
    for model in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
        assert _parameter(model, "reasoning_mode").options == ["standard", "pro"]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "gpt-5.6-sol",
            ["none", "low", "medium", "high", "xhigh", "max"],
        ),
        (
            "gpt-5.5",
            ["none", "low", "medium", "high", "xhigh"],
        ),
        (
            "gpt-5.4-mini",
            ["none", "low", "medium", "high", "xhigh"],
        ),
        ("gpt-5.5-pro", ["medium", "high", "xhigh"]),
        ("gpt-5.4-pro", ["medium", "high", "xhigh"]),
    ],
)
def test_reasoning_effort_options_are_model_specific(model, expected):
    assert _parameter(model, "reasoning_effort").options == expected


def test_sampling_penalties_are_only_exposed_for_gpt41():
    assert {"frequency_penalty", "presence_penalty"} <= _parameter_names("gpt-4.1")
    assert "frequency_penalty" not in _parameter_names("gpt-5.6-terra")
    assert "presence_penalty" not in _parameter_names("gpt-5.5")


def test_pro_capabilities_match_endpoint_contract():
    gpt55_pro = OPENAI_MODELS["gpt-5.5-pro"]
    assert gpt55_pro.api_path == "/responses"
    assert gpt55_pro.support_streaming is False
    assert gpt55_pro.supports_json_mode is True

    gpt54_pro = OPENAI_MODELS["gpt-5.4-pro"]
    assert gpt54_pro.api_path == "/responses"
    assert gpt54_pro.support_streaming is True
    assert gpt54_pro.supports_json_mode is False
    assert supports_json_mode("gpt-5.4-pro-2026-03-05") is False


def test_openai_cache_prices_cover_gpt56_writes_and_gpt55_pro_no_discount():
    for model in ("gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"):
        config = OPENAI_MODELS[model]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.1
        )
        assert config.cache_write_cost_hint == pytest.approx(
            config.input_cost_hint * 1.25
        )

    assert OPENAI_MODELS["gpt-5.5-pro"].cache_read_cost_hint == 0


def test_gpt41_context_window_uses_exact_documented_limit():
    for model in ("gpt-4.1", "gpt-4.1-mini"):
        assert OPENAI_MODELS[model].maximum_context_tokens == 1_047_576


@pytest.mark.parametrize(
    ("model", "input_tokens", "expected"),
    [
        ("gpt-5.6-sol", 272_000, (1.0, 1.0)),
        ("gpt-5.6-terra", 272_001, (2.0, 1.5)),
        ("gpt-5.5-pro", 500_000, (2.0, 1.5)),
        ("gpt-5.4", 300_000, (2.0, 1.5)),
        ("gpt-5.4-mini", 300_000, (1.0, 1.0)),
        ("gpt-4.1", 500_000, (1.0, 1.0)),
    ],
)
def test_long_context_pricing_multipliers(model, input_tokens, expected):
    assert get_long_context_pricing_multipliers(model, input_tokens) == expected


class TestGpt6Astra:
    """GPT-6 Astra's contract differs from GPT-5.6's in ways that fail as 400s."""

    @pytest.mark.parametrize(
        "spelling",
        ["gpt-6-astra", "gpt-6", "gpt-6-astra-fast", "gpt-6-fast", "gpt-6-astra-2026-09-03"],
    )
    def test_every_spelling_answers_the_same(self, spelling):
        # A latency suffix, the family alias and a dated snapshot are all the
        # same model. Answering them per-helper is how `-fast` came to be
        # recognised as GPT-6 while escaping the long-context surcharge.
        assert is_gpt6_model(spelling)
        assert not supports_temperature(spelling)
        assert get_token_param_name(spelling) == "max_completion_tokens"
        assert tools_require_responses_api(spelling)
        assert get_long_context_pricing_multipliers(spelling, 300_000) == (2.0, 1.5)
        assert unsupported_request_params(spelling) == {
            "logprobs",
            "prompt_cache_retention",
            "temperature",
            "top_logprobs",
            "top_p",
        }

    def test_effort_scale_drops_none(self):
        # Astra rejects `none`/`minimal`; GPT-5.6 still takes `none`. Offering a
        # level the model refuses puts a 400 behind a UI dropdown.
        assert _parameter("gpt-6-astra", "reasoning_effort").options == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        assert "none" in _parameter("gpt-5.6-sol", "reasoning_effort").options

    def test_temperature_is_not_offered(self):
        assert "temperature" not in _parameter_names("gpt-6-astra")
        assert "max_tokens" not in _parameter_names("gpt-6-astra")

    def test_models_with_no_removals_report_none(self):
        # The drop list must not leak onto models that still accept these.
        for model in ("gpt-5.6-sol", "gpt-5.4", "gpt-4.1"):
            assert unsupported_request_params(model) == frozenset()

    def test_pricing_matches_published_rates(self):
        config = OPENAI_MODELS["gpt-6-astra"]
        assert (config.input_cost_hint, config.output_cost_hint) == (10.0, 50.0)
        assert config.cache_read_cost_hint == 1.0
        assert config.cache_write_cost_hint == 12.5
        assert config.maximum_context_tokens == 1_050_000
        assert config.maximum_output_tokens == 128_000


class TestGpt6SolAndLuna:
    """Sol and Luna share Astra's contract everywhere EXCEPT the effort scale."""

    @pytest.mark.parametrize(
        "spelling",
        [
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6-sol-fast",
            "gpt-6-luna-fast",
            "gpt-6-sol-2026-09-22",
        ],
    )
    def test_every_spelling_answers_the_same(self, spelling):
        # Same reasoning as the Astra case: the latency suffix and a dated
        # snapshot are the same model, and a helper that disagrees is how a
        # request goes out carrying a parameter the model rejects.
        assert is_gpt6_model(spelling)
        assert not supports_temperature(spelling)
        assert get_token_param_name(spelling) == "max_completion_tokens"
        assert tools_require_responses_api(spelling)
        assert get_long_context_pricing_multipliers(spelling, 300_000) == (2.0, 1.5)
        assert unsupported_request_params(spelling) == {
            "logprobs",
            "prompt_cache_retention",
            "temperature",
            "top_logprobs",
            "top_p",
        }

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna"])
    def test_effort_scale_keeps_none_unlike_astra(self, model):
        # The one place the family is NOT uniform. `none` is load-bearing here:
        # Chat Completions will only call function tools at effort `none`, so
        # withholding it forces every tool call onto the Responses API. Astra
        # returns a 400 on the same value, which is why the two are separate
        # sets rather than one.
        assert _parameter(model, "reasoning_effort").options == [
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        assert "none" not in _parameter("gpt-6-astra", "reasoning_effort").options

    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna"])
    def test_sampling_and_completion_params_match_the_family(self, model):
        names = _parameter_names(model)
        assert "temperature" not in names
        assert "max_tokens" not in names
        assert "max_completion_tokens" in names
        # Pro is a mode on these ids, not a separate slug.
        assert _parameter(model, "reasoning_mode").options == ["standard", "pro"]

    def test_pro_is_a_mode_not_a_model_slug(self):
        assert "gpt-6-sol-pro" not in OPENAI_MODELS
        assert "gpt-6-luna-pro" not in OPENAI_MODELS

    def test_there_is_no_gpt6_terra(self):
        # OpenAI did not carry the GPT-5.6 mid tier into this generation. A
        # `gpt-6-terra` entry would be an id that 404s.
        assert "gpt-6-terra" not in OPENAI_MODELS

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("gpt-6-sol", (2.0, 10.0, 0.20, 2.5)),
            ("gpt-6-luna", (0.10, 0.50, 0.01, 0.125)),
        ],
    )
    def test_pricing_matches_published_rates(self, model, expected):
        config = OPENAI_MODELS[model]
        assert (
            config.input_cost_hint,
            config.output_cost_hint,
            config.cache_read_cost_hint,
            config.cache_write_cost_hint,
        ) == expected
        assert config.maximum_context_tokens == 1_050_000
        assert config.maximum_output_tokens == 128_000

    @pytest.mark.parametrize(
        ("newer", "older"),
        [("gpt-6-sol", "gpt-5.6-sol"), ("gpt-6-luna", "gpt-5.6-luna")],
    )
    def test_each_undercuts_the_gpt56_tier_it_succeeds(self, newer, older):
        # The reason both GPT-5.6 entries are now marked legacy. If a future
        # reprice inverts this, the descriptions saying "half the price" are
        # wrong and this fails rather than going stale silently.
        assert OPENAI_MODELS[newer].input_cost_hint < OPENAI_MODELS[older].input_cost_hint
        assert (
            OPENAI_MODELS[newer].output_cost_hint < OPENAI_MODELS[older].output_cost_hint
        )


class TestGpt61Sol:
    """GPT-6.1 Sol takes GPT-6's parameter contract but ASTRA's effort scale.

    The trap this guards is the tier name: it succeeds `gpt-6-sol`, so the
    obvious move is to clone that entry. Doing so would advertise effort `none`
    (a 400 here) and `reasoning.mode: "pro"` (undocumented for 6.1), and bill
    cached input at twice the real rate.
    """

    @pytest.mark.parametrize(
        "spelling",
        ["gpt-6.1-sol", "gpt-6.1-sol-fast", "gpt-6.1-sol-2026-09-29"],
    )
    def test_every_spelling_answers_the_same(self, spelling):
        assert is_gpt6_model(spelling)
        assert not supports_temperature(spelling)
        assert get_token_param_name(spelling) == "max_completion_tokens"
        assert tools_require_responses_api(spelling)
        assert get_long_context_pricing_multipliers(spelling, 300_000) == (2.0, 1.5)
        assert unsupported_request_params(spelling) == {
            "logprobs",
            "prompt_cache_retention",
            "temperature",
            "top_logprobs",
            "top_p",
        }

    def test_effort_scale_follows_astra_not_the_sol_it_succeeds(self):
        # OpenAI's model page lists low..max and marks `none`/`minimal` as not
        # supported. `gpt-6-sol` keeps `none`, so copying that tier's scale
        # across would put a 400 behind a UI dropdown.
        assert _parameter("gpt-6.1-sol", "reasoning_effort").options == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        assert "none" in _parameter("gpt-6-sol", "reasoning_effort").options

    def test_pro_mode_is_not_offered(self):
        # `reasoning.mode` is documented on GPT-5.6, Astra and GPT-6 Sol/Luna,
        # but not on this tier. It stays off until OpenAI publishes it.
        assert "reasoning_mode" not in _parameter_names("gpt-6.1-sol")
        assert "reasoning_mode" in _parameter_names("gpt-6-sol")

    def test_temperature_and_max_tokens_are_not_offered(self):
        names = _parameter_names("gpt-6.1-sol")
        assert "temperature" not in names
        assert "max_tokens" not in names
        assert "max_completion_tokens" in names

    def test_pricing_matches_published_rates(self):
        config = OPENAI_MODELS["gpt-6.1-sol"]
        assert (config.input_cost_hint, config.output_cost_hint) == (2.0, 10.0)
        assert config.cache_write_cost_hint == 2.5
        assert config.maximum_context_tokens == 1_050_000
        assert config.maximum_output_tokens == 128_000

    def test_cached_input_is_half_the_rest_of_the_family(self):
        # The only price that moved from GPT-6 Sol, and the reason 6.1 cannot
        # reuse the family's 0.1x cache-read assumption: reads are 5% of input
        # here. Getting this wrong overstates cached spend by 2x.
        config = OPENAI_MODELS["gpt-6.1-sol"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.05
        )
        assert config.cache_read_cost_hint == pytest.approx(
            OPENAI_MODELS["gpt-6-sol"].cache_read_cost_hint / 2
        )

    def test_input_and_output_prices_match_the_tier_it_succeeds(self):
        # Unlike every other succession in this catalog, 6.1 did NOT undercut
        # its predecessor on input/output. A description claiming it is cheaper
        # per token would be wrong.
        newer = OPENAI_MODELS["gpt-6.1-sol"]
        older = OPENAI_MODELS["gpt-6-sol"]
        assert newer.input_cost_hint == older.input_cost_hint
        assert newer.output_cost_hint == older.output_cost_hint

    def test_the_cancelled_and_unreleased_ids_are_absent(self):
        # GPT-6.1 Astra was cancelled over safety findings and there is no
        # GPT-6.1 Luna. Each would be an id that 404s. `gpt-6.1-terra` was in
        # this list until it shipped on October 26, 2026 — see TestGpt61Terra.
        for model in ("gpt-6.1-astra", "gpt-6.1-luna"):
            assert model not in OPENAI_MODELS

    def test_the_tier_does_not_share_one_effort_scale(self):
        # The sibling restores `none`, so a reader cannot infer either model's
        # scale from the tier name.
        assert "none" not in reasoning_effort_levels("gpt-6.1-sol")
        assert "none" in reasoning_effort_levels("gpt-6.1-terra")

    def test_ultrafast_is_a_service_tier_not_a_model_id(self):
        # Three speed tiers with three shapes: standard, the `-fast` suffix on
        # the id, and `service_tier: "ultrafast"`. Only the suffix is part of a
        # model spelling.
        assert "gpt-6.1-sol-ultrafast" not in OPENAI_MODELS
        assert "gpt-6-astra-ultrafast" not in OPENAI_MODELS


class TestGpt61Terra:
    """GPT-6.1 Terra, generally available October 26, 2026.

    The mid tier OpenAI skipped in GPT-6 and brought back one generation later,
    which is why this catalog carried "there is no GPT-6 successor to Terra" as
    settled across three audits.
    """

    def test_pricing_matches_published_rates(self):
        config = OPENAI_MODELS["gpt-6.1-terra"]
        assert (config.input_cost_hint, config.output_cost_hint) == (1.0, 5.0)
        assert config.cache_read_cost_hint == 0.05
        assert config.cache_write_cost_hint == 1.25
        assert config.maximum_context_tokens == 1_050_000
        assert config.maximum_output_tokens == 128_000

    def test_cached_input_follows_the_gpt61_rate_not_gpt6s(self):
        # 5% of input, like its 6.1 sibling — not the 10% the GPT-6 tier reads
        # at. Assuming the family rate here overstates cached spend by 2x.
        config = OPENAI_MODELS["gpt-6.1-terra"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.05
        )
        assert OPENAI_MODELS["gpt-6-luna"].cache_read_cost_hint == pytest.approx(
            OPENAI_MODELS["gpt-6-luna"].input_cost_hint * 0.1
        )

    def test_it_undercuts_the_tier_it_succeeds(self):
        # Unlike the 6.1 Sol succession, this one IS cheaper per token — half
        # the input and well under half the output of GPT-5.6 Terra.
        newer = OPENAI_MODELS["gpt-6.1-terra"]
        older = OPENAI_MODELS["gpt-5.6-terra"]
        assert newer.input_cost_hint < older.input_cost_hint
        assert newer.output_cost_hint < older.output_cost_hint

    def test_effort_restores_none(self):
        # Load-bearing, not cosmetic: the client DROPS a level the catalog
        # omits, so inheriting its sibling's scale would silently discard a
        # configured `effort="none"` — the one level at which Chat Completions
        # calls function tools.
        assert reasoning_effort_levels("gpt-6.1-terra") == (
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )
        assert "none" in _parameter("gpt-6.1-terra", "reasoning_effort").options

    def test_pro_mode_is_not_offered(self):
        # Undocumented on the 6.1 tier, same as its sibling.
        assert "reasoning_mode" not in _parameter_names("gpt-6.1-terra")

    def test_it_takes_the_gpt6_parameter_contract(self):
        names = _parameter_names("gpt-6.1-terra")
        assert "temperature" not in names
        assert "max_tokens" not in names
        assert "max_completion_tokens" in names
        assert unsupported_request_params("gpt-6.1-terra") == frozenset(
            {"logprobs", "prompt_cache_retention", "temperature", "top_logprobs", "top_p"}
        )

    def test_it_carries_the_long_context_surcharge(self):
        assert get_long_context_pricing_multipliers("gpt-6.1-terra", 272_001) == (2.0, 1.5)
        assert get_long_context_pricing_multipliers("gpt-6.1-terra", 272_000) == (1.0, 1.0)

    def test_input_modality_flags_match_the_rest_of_gpt6(self):
        # OpenAI's model page lists text and image for Terra, Astra and 6.1 Sol
        # alike, while all three carry support_files=True here because PDF
        # arrives as a Responses-API `file` input rather than a listed
        # modality. Whether that flag is right is a family-wide question; this
        # pins Terra to its siblings so it is never flipped for Terra alone.
        terra = OPENAI_MODELS["gpt-6.1-terra"]
        for sibling in ("gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol", "gpt-6-luna"):
            assert terra.support_files == OPENAI_MODELS[sibling].support_files
            assert terra.support_images == OPENAI_MODELS[sibling].support_images


def test_reasoning_effort_levels_match_the_ui_options():
    """The client's per-model scale and the importer's dropdown are one table."""
    for model in OPENAI_MODELS:
        options = [p for p in get_parameters_for_model(model) if p.field_name == "reasoning_effort"]
        assert reasoning_effort_levels(model) == tuple(options[0].options if options else ())


def test_reasoning_effort_levels_follow_the_fast_variant():
    assert reasoning_effort_levels("gpt-6-sol-fast") == reasoning_effort_levels("gpt-6-sol")
    assert "none" not in reasoning_effort_levels("gpt-6.1-sol")
    assert reasoning_effort_levels("gpt-4.1") == ()


class TestGpt62:
    """GPT-6.2 Astra and Sol, generally available November 17, 2026.

    Two traps here, and they pull in opposite directions. Astra's is the
    price: it is the first top-tier OpenAI release in this catalog that is
    CHEAPER than the model it supersedes on every column, so an audit that
    assumes "newer flagship costs more" writes the wrong hints. Sol's is the
    opposite — its rates are IDENTICAL to `gpt-6.1-sol`'s, so the entry looks
    like a duplicate and the temptation is to treat the swap as cosmetic.
    Both share Astra's effort scale rather than the one belonging to the tier
    whose name Sol carries.
    """

    @pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
    @pytest.mark.parametrize("suffix", ["", "-fast", "-2026-11-17"])
    def test_every_spelling_answers_the_same(self, model, suffix):
        spelling = f"{model}{suffix}"
        assert is_gpt6_model(spelling)
        assert not supports_temperature(spelling)
        assert get_token_param_name(spelling) == "max_completion_tokens"
        assert tools_require_responses_api(spelling)
        assert get_long_context_pricing_multipliers(spelling, 300_000) == (2.0, 1.5)
        assert get_long_context_pricing_multipliers(spelling, 272_000) == (1.0, 1.0)
        assert unsupported_request_params(spelling) == {
            "logprobs",
            "prompt_cache_retention",
            "temperature",
            "top_logprobs",
            "top_p",
        }

    @pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
    def test_effort_scale_is_astras_for_both(self, model):
        # Unlike GPT-6.1, the 6.2 tier is uniform: both models reject `none`
        # and `minimal`. Sol inheriting GPT-6 Sol's scale here would put a 400
        # behind a UI dropdown, and would also claim Chat Completions can call
        # function tools on it.
        assert _parameter(model, "reasoning_effort").options == [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ]
        assert "none" in _parameter("gpt-6-sol", "reasoning_effort").options

    @pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
    def test_pro_mode_is_not_offered(self, model):
        # `reasoning.mode` is documented on GPT-5.6, Astra and GPT-6 Sol/Luna,
        # and on neither 6.1 nor 6.2. Note the newest model in the catalog
        # therefore offers no pro mode while the model it supersedes does.
        assert "reasoning_mode" not in _parameter_names(model)
        assert "reasoning_mode" in _parameter_names("gpt-6-astra")

    def test_astra_undercuts_the_astra_it_supersedes_on_every_column(self):
        new, old = OPENAI_MODELS["gpt-6.2-astra"], OPENAI_MODELS["gpt-6-astra"]
        assert (new.input_cost_hint, new.output_cost_hint) == (8.0, 40.0)
        assert new.input_cost_hint < old.input_cost_hint
        assert new.output_cost_hint < old.output_cost_hint
        assert new.cache_read_cost_hint < old.cache_read_cost_hint
        assert new.cache_write_cost_hint < old.cache_write_cost_hint

    def test_sol_is_priced_exactly_like_the_sol_it_supersedes(self):
        # Pinned because the gain is capability, not rate: a costing model
        # built on 6.1 Sol carries over unchanged, and a reviewer who "fixes"
        # one of these numbers to make the newer model look dearer is wrong.
        new, old = OPENAI_MODELS["gpt-6.2-sol"], OPENAI_MODELS["gpt-6.1-sol"]
        for field in (
            "input_cost_hint",
            "output_cost_hint",
            "cache_read_cost_hint",
            "cache_write_cost_hint",
        ):
            assert getattr(new, field) == getattr(old, field), field

    @pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol"])
    def test_cached_input_is_five_percent_of_input(self, model):
        # The GPT-6.2 tier reads cache at 5% of input, like GPT-6.1 and unlike
        # the GPT-6 tier's 10%. Costing Astra off the 10% ratio overstates its
        # cached tokens 2x.
        config = OPENAI_MODELS[model]
        assert config.cache_read_cost_hint == pytest.approx(config.input_cost_hint * 0.05)
        assert config.cache_write_cost_hint == pytest.approx(config.input_cost_hint * 1.25)

    def test_there_is_no_62_terra_or_luna(self):
        # The 6.2 release covered Astra and Sol only; either id would 404.
        assert "gpt-6.2-terra" not in OPENAI_MODELS
        assert "gpt-6.2-luna" not in OPENAI_MODELS


class TestGpt63Astra:
    """GPT-6.3 Astra, generally available December 11, 2026 — Astra alone.

    The trap here is the OPPOSITE of the one GPT-6.2 set. 6.2 Astra undercut
    the Astra it superseded on every column, which made "a new flagship is
    cheaper" look like the rule; 6.3 Astra matched 6.2's rates exactly. So
    neither direction is a rule, and the equality below is asserted on purpose
    rather than inherited from the 6.2 class — a reviewer who "fixes" one of
    these numbers to make the newer model differ is wrong.

    The other thing pinned here is a NEGATIVE: persistent reasoning mode is
    real and documented, and it is deliberately NOT an effort option, because
    OpenAI's instruction is to omit the parameter and this catalog's effort
    list is the set of values the client sends one of.
    """

    @pytest.mark.parametrize("suffix", ["", "-fast", "-2026-12-11"])
    def test_every_spelling_answers_the_same(self, suffix):
        spelling = f"gpt-6.3-astra{suffix}"
        assert is_gpt6_model(spelling)
        assert not supports_temperature(spelling)
        assert get_token_param_name(spelling) == "max_completion_tokens"
        assert tools_require_responses_api(spelling)
        assert get_long_context_pricing_multipliers(spelling, 300_000) == (2.0, 1.5)
        assert get_long_context_pricing_multipliers(spelling, 272_000) == (1.0, 1.0)
        assert unsupported_request_params(spelling) == {
            "logprobs",
            "prompt_cache_retention",
            "temperature",
            "top_logprobs",
            "top_p",
        }

    def test_price_is_identical_to_the_astra_it_supersedes(self):
        # Pinned because the gain is capability, not rate. GPT-6.2 Astra was
        # cheaper than GPT-6 Astra on all four columns; this release moved
        # none of them, so an audit cannot carry "newer is cheaper" forward as
        # a pattern. See `test_astra_undercuts_the_astra_it_supersedes_on_
        # every_column` above for the release this one is NOT like.
        new, old = OPENAI_MODELS["gpt-6.3-astra"], OPENAI_MODELS["gpt-6.2-astra"]
        assert (new.input_cost_hint, new.output_cost_hint) == (8.0, 40.0)
        for field in (
            "input_cost_hint",
            "output_cost_hint",
            "cache_read_cost_hint",
            "cache_write_cost_hint",
        ):
            assert getattr(new, field) == getattr(old, field), field

    def test_cached_input_is_five_percent_of_input(self):
        # The 5% cache-read ratio GPT-6.1 Sol introduced carries into 6.3; the
        # GPT-6 tier reads at 10%, so costing this model off that ratio
        # overstates its cached tokens 2x.
        config = OPENAI_MODELS["gpt-6.3-astra"]
        assert config.cache_read_cost_hint == pytest.approx(
            config.input_cost_hint * 0.05
        )
        assert config.cache_write_cost_hint == pytest.approx(
            config.input_cost_hint * 1.25
        )

    def test_effort_scale_is_astras_and_excludes_persistent(self):
        # Low through max, exactly as on both 6.2 models: `none` and `minimal`
        # are a 400, so Chat Completions cannot call function tools here.
        assert reasoning_effort_levels("gpt-6.3-astra") == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )
        # The negative that matters: persistent reasoning is used by OMITTING
        # the effort parameter, not by sending a value, so it must never
        # appear as an option. The client sends one of these strings; an
        # undocumented `persistent` would be a 400 behind a dropdown.
        assert "persistent" not in reasoning_effort_levels("gpt-6.3-astra")
        assert "none" in reasoning_effort_levels("gpt-6-sol")

    def test_pro_mode_is_not_offered(self):
        # `reasoning.mode` is documented on GPT-5.6, GPT-6 Astra and GPT-6
        # Sol/Luna, and on none of 6.1, 6.2 or 6.3. The newest model in the
        # catalog therefore offers no pro mode while GPT-6 Astra, three
        # releases behind it, does — correct, not an oversight.
        assert "reasoning_mode" not in _parameter_names("gpt-6.3-astra")
        assert "reasoning_mode" in _parameter_names("gpt-6-astra")

    def test_it_is_astra_only(self):
        # The 6.3 release covered Astra alone — OpenAI's release FAQ says
        # there is no GPT-6.3 Sol — so all three sibling ids would 404, and
        # the 6.2 Sol / 6.1 Terra / GPT-6 Luna entries stay current.
        for absent in ("gpt-6.3-sol", "gpt-6.3-terra", "gpt-6.3-luna"):
            assert absent not in OPENAI_MODELS
        for current in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"):
            assert current in OPENAI_MODELS

    def test_window_and_output_cap_match_the_family(self):
        config = OPENAI_MODELS["gpt-6.3-astra"]
        assert config.maximum_context_tokens == 1_050_000
        assert config.maximum_output_tokens == 128_000
        # The `max_completion_tokens` map's `default` is 100000, below every
        # model here, so a missing key silently caps this model 28K short of
        # its real ceiling. `test_output_cap_map_covers_every_catalogued_model`
        # is the general guard; this asserts the value for the newest entry.
        cap = _parameter("gpt-6.3-astra", "max_completion_tokens")
        assert cap.max_value["gpt-6.3-astra"] == 128_000


def test_output_cap_maps_cover_every_catalogued_model():
    """Both OpenAI maps, reasoning and non-reasoning, against the catalog.

    The reasoning map's `default` is 100000, BELOW every model here, so a
    model left out of it is capped 28K short of its real 128K ceiling and
    `load_llm_models` persists that. Nothing else fails when a key is missing,
    which is how `gpt-6.2-astra` and `gpt-6.2-sol` were first added without
    one. The `max_tokens` map (the gpt-4.1 pair) is checked too, because
    splitting the catalog by `token_param_name` and only guarding one half
    would leave the other half exactly as unguarded as before.

    The shared helper carries the reasoning; `tests/utils/assertions.py` also
    records which provider maps are NOT covered.
    """
    reasoning = {
        name: config
        for name, config in OPENAI_MODELS.items()
        if get_token_param_name(name) == "max_completion_tokens"
    }
    standard = {
        name: config
        for name, config in OPENAI_MODELS.items()
        if get_token_param_name(name) == "max_tokens"
    }
    assert reasoning and standard, "expected both halves of the catalog to be populated"
    assert_output_cap_map_matches_catalog(
        reasoning, OPENAI_PARAMETERS, "max_completion_tokens"
    )
    assert_output_cap_map_matches_catalog(standard, OPENAI_PARAMETERS, "max_tokens")
