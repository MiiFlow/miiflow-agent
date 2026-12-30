"""Contract tests for Gemini model pricing and parameter behaviour."""

import pytest

from tests.utils.assertions import assert_output_cap_map_matches_catalog

from miiflow_agent.models.google import (
    _ROUTED_MODEL_IDS,
    GOOGLE_MODELS,
    GOOGLE_PARAMETERS,
    THINKING_LEVELS,
    bills_cache_writes,
    get_token_param_name,
    supports_temperature,
    thinking_level_for,
    thinking_levels,
)

# Google's standard context-caching multiplier: a cache read costs a tenth of
# the model's base input rate. Google publishes a per-model figure rather than a
# ratio, and the ratio is what every catalogued figure was cross-checked against
# when the official pricing table could not be fetched — a new model whose
# quoted cache rate does not hold it is usually the batch or the
# post-introductory column misread.
#
# It is a default, NOT an invariant, which is why the exceptions are a mapping
# rather than something to bend a rate to fit. A future audit that finds a real
# non-conforming rate (Anthropic already publishes 0.025x and 0.05x tiers, and
# Google prices 3.1 Flash-Lite's AUDIO cache reads at 0.1x a different base)
# records it here and keeps the true number in the catalog. Entering a wrong
# figure to keep this test green is the one thing it must not cause.
_CACHE_READ_RATIO = 0.1
_CACHE_READ_RATIO_EXCEPTIONS: dict[str, float] = {
    # 0.05x IS THE WHOLE GEMINI 4 LINE, NOT AN ARGON QUIRK. Argon was the first
    # Google model here to break the 0.1x default, and when Carbon and Hydrogen
    # were catalogued on November 16, 2026 both arrived at the same ratio —
    # so read this as "Gemini 4 reads cache at 5%, Gemini 3.x at 10%", and
    # expect the next Gemini 4 model to need an entry here too.
    #
    # Each is a published figure rather than a misread column:
    #   * gemini-4-carbon — $2 input against $0.10 cached through November 30,
    #     2026, and $4 against $0.20 from December 1, which is what the catalog
    #     carries. 0.05x on both sides of the step-up, so the RATIO survived
    #     the price change even though the rates did not — this test passed
    #     unchanged across it, which is exactly why it is written as a ratio.
    #     Google describes the same thing as "95% off" on the Gemini API.
    #     gemini-4-argon shared both rates and the same step-up at the same
    #     ratio; its catalog entry was removed on December 7, 2026 (deprecated
    #     and routed to Carbon), so it no longer needs a key here.
    #   * gemini-4-hydrogen — $1.50 input against $0.075 cached, and these
    #     are STANDARD rates with no announced step-up, so unlike the two above
    #     this pair of numbers is not expected to move at all.
    #   * gemini-4-neon — $3 input against $0.15 cached, catalogued
    #     November 23, 2026. STANDARD rates, no step-up, and no long-context
    #     surcharge, so like Hydrogen this pair is not expected to move. It is
    #     the fourth Gemini 4 model to arrive at 0.05x, which is what the note
    #     above predicted, so the "Gemini 4 reads cache at 5%" reading now has
    #     four independent confirmations rather than three.
    #
    # Note the near-collision with the Flash tier: Hydrogen's $0.075 cached rate is
    # half of gemini-3.8-flash's and gemini-3.6-flash's $0.15, although all
    # three have charged $1.50 for input since January 1, 2027. Same input
    # rate, different ratio, different tier.
    #   * gemini-helium — $1.50 input against $0.075 cached, catalogued
    #     December 20, 2026. Hydrogen's numbers exactly, which is why this key
    #     is a copy of Hydrogen's: Helium succeeds Hydrogen at an unchanged
    #     price. It is the FIFTH id here at 0.05x and the first WITHOUT a
    #     generation number — Google dropped the "4" on this release — so read
    #     the note above as "the modern line reads cache at 5%, Gemini 3.x at
    #     10%" rather than as a property of the string "gemini-4".
    "gemini-helium": 0.05,
    "gemini-4-carbon": 0.05,
    "gemini-4-neon": 0.05,
    "gemini-4-hydrogen": 0.05,
}


@pytest.mark.parametrize("name", sorted(GOOGLE_MODELS))
def test_cached_input_holds_googles_standard_ratio(name):
    config = GOOGLE_MODELS[name]
    ratio = _CACHE_READ_RATIO_EXCEPTIONS.get(name, _CACHE_READ_RATIO)
    assert config.cache_read_cost_hint == pytest.approx(
        config.input_cost_hint * ratio
    ), name


def test_tiered_and_conditional_cache_rates_are_not_hidden_by_the_flat_hint():
    # gemini-3.1-pro's $0.20 is the under-200K tier; above it Google charges
    # $0.40, and nothing in ModelConfig can express the tier — the same gap its
    # $2/$12 input price already has, since get_long_context_pricing_multipliers
    # is applied for OpenAI only. Pinned so the figure reads as the lower tier
    # rather than as the model's only rate.
    assert GOOGLE_MODELS["gemini-3.1-pro"].cache_read_cost_hint == 0.20
    assert GOOGLE_MODELS["gemini-3.1-pro"].input_cost_hint == 2.0


@pytest.mark.parametrize("name", sorted(GOOGLE_MODELS))
def test_every_model_declares_a_cache_read_rate(name):
    # 0.0 means "undeclared", which bills cached tokens at the full input rate.
    assert GOOGLE_MODELS[name].cache_read_cost_hint > 0, name


def test_the_current_flash_models_share_one_price():
    # 3.7 Flash used to be the third of these. Google deprecated it on
    # October 8, 2026 and routes its id to 3.8 Flash, so it is no longer
    # carried; 3.6 Flash stays because it was not deprecated.
    flash = ("gemini-3.8-flash", "gemini-3.6-flash")
    prices = {
        (
            GOOGLE_MODELS[name].input_cost_hint,
            GOOGLE_MODELS[name].output_cost_hint,
            GOOGLE_MODELS[name].cache_read_cost_hint,
        )
        for name in flash
    }
    # Standard rates since January 1, 2027. The introductory $0.75 / $3.75 /
    # $0.075 ended on December 31, 2026. Pinned so the step-up is not applied
    # a second time.
    assert prices == {(1.50, 7.50, 0.15)}


def test_flash_models_are_not_carried_at_their_batch_rate():
    # Google runs the Batch API at a flat 50% off input and output, so every
    # rate here has a halved twin that reads like a plausible standard rate.
    # Two audits have already mistaken one for a price cut (the September 30,
    # 2026 audit carried the now-removed gemini-3.5-flash at its batch rate and
    # read it as evidence of a cut that never happened). The Flash tier is the
    # easiest to get wrong, because its batch rate since January 1, 2027 is the
    # same $0.75/$3.75 that was its introductory standard rate until then.
    for name in ("gemini-3.8-flash", "gemini-3.6-flash"):
        config = GOOGLE_MODELS[name]
        assert (config.input_cost_hint, config.output_cost_hint) == (1.50, 7.50), name


def test_auto_routed_model_ids_are_not_in_the_catalog():
    # Google deprecated both of these on October 8, 2026 WITHOUT retiring the
    # endpoints: a request naming either succeeds and is silently answered by
    # another model (3.7 Flash -> 3.8 Flash, 3.5 Flash -> 3.6 Flash). A
    # ModelConfig promises "this id gets you this model at these rates", which
    # is false for a routed id — gemini-3.5-flash in particular was carried at
    # $1.50/$9.00 with temperature support while actually being served by a
    # model that billed $0.75/$3.75 and ignores sampling parameters. A routed id
    # is worse to carry than a retired one, which at least fails loudly, so
    # neither may come back without the routing being gone.
    for name in ("gemini-3.7-flash", "gemini-3.5-flash"):
        assert name not in GOOGLE_MODELS, name


def test_routed_ids_still_report_sampling_params_as_ineffective():
    # The other half of the removal, and the easy half to get wrong: both ids
    # are still CALLABLE (Google routes rather than rejects), and
    # supports_temperature() defaults to True for a model it does not
    # recognise. So taking them out of GOOGLE_MODELS without leaving them in
    # _NO_SAMPLING_PARAMS flips them False -> True and makes the client send a
    # `temperature` the answering model ignores. For gemini-3.5-flash this is
    # also stricter than the catalog entry was: it declared
    # supports_temperature=True, which stopped being true once its requests
    # began being served by 3.6 Flash.
    for name in ("gemini-3.7-flash", "gemini-3.5-flash"):
        assert supports_temperature(name) is False, name


def test_routed_ids_drop_sampling_params_through_their_release_suffixes():
    # REGRESSION, found reviewing the gemini-4-argon removal. `supports_-
    # temperature` resolves an unknown id by substring against the catalog and
    # then falls back to `_NO_SAMPLING_PARAMS`, defaulting to True when neither
    # matches. While a routed id was ALSO a catalog name its suffixed spellings
    # were caught for free — "gemini-4-argon" is a substring of
    # "gemini-4-argon-latest" — so removing the entry silently moved every
    # suffixed spelling onto the exact-match fallback, which missed them and
    # returned the permissive default. That would put a `temperature` on the
    # wire for a model that ignores it: the silent no-op `_NO_SAMPLING_PARAMS`
    # exists to prevent, reintroduced by a removal rather than by an addition.
    #
    # Asserted for all three routed ids, not just Argon, because the same gap
    # was latent on the October 26, 2026 pair from the day they were removed.
    for base in ("gemini-4-argon", "gemini-3.7-flash", "gemini-3.5-flash"):
        for spelling in (
            base,
            f"{base}-latest",
            f"{base}-001",
            f"{base}-preview",
            f"models/{base}-latest",
            f"{base.upper()}-LATEST",
        ):
            assert supports_temperature(spelling) is False, spelling


def test_sampling_params_are_dropped_from_gemini_3_6_onward():
    for name in ("gemini-4-carbon", "gemini-4-hydrogen", "gemini-4-argon",
                 "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
        assert supports_temperature(name) is False, name
    # The 3.1 pair are the last models here that a temperature actually
    # reaches; gemini-3.5-flash was the third until it was removed.
    for name in ("gemini-3.1-pro", "gemini-3.1-flash-lite"):
        assert supports_temperature(name) is True, name


def test_every_model_uses_max_output_tokens():
    for name, config in GOOGLE_MODELS.items():
        assert config.token_param_name == "max_output_tokens", name
        assert get_token_param_name(name) == "max_output_tokens", name


def test_gemini_4_carbon_is_catalogued_at_its_post_step_up_standard_rate():
    # Carbon went generally available on the PAID Gemini API on November 10,
    # 2026, which is what four earlier audits were waiting for — it was
    # Fairwind-gated before that, and a published rate card was deliberately
    # NOT treated as grounds to catalogue it, because a priced id nobody can
    # call is a 404 with a number attached. THE RATES BELOW ARE THE STANDARD
    # tier, carried one day ahead of the date they take effect: the
    # introductory $2 / $10 with cached input at $0.10 runs through
    # November 30, 2026, and from December 1, 2026 Google charges $4 / $20
    # with cached input at $0.20.
    # Applied at the November 30, 2026 audit on BOTH this model and Argon, on
    # the same date, as five earlier audits said it would have to be. The
    # direction of the standing caveat is now REVERSED: these are standard
    # rates, so a cost reconstructed for traffic dated on or before
    # November 30, 2026 must HALVE them rather than double them.
    config = GOOGLE_MODELS["gemini-4-carbon"]
    assert config.model_identifier == "models/gemini-4-carbon"
    assert (config.input_cost_hint, config.output_cost_hint) == (4.0, 20.0)
    assert config.cache_read_cost_hint == 0.20


def test_gemini_4_carbon_shares_argons_non_streaming_output_cap():
    # Same three-number shape as Argon, same reason for carrying the smallest:
    # GeminiClient's non-streaming path is a direct POST to
    # `:generateContent`, which tops out at 32,768.
    config = GOOGLE_MODELS["gemini-4-carbon"]
    assert config.maximum_context_tokens == 1048576
    assert config.maximum_output_tokens == 32768


def test_gemini_4_hydrogen_carries_standard_not_introductory_rates():
    # THE ONE GEMINI 4 MODEL WITH NO SCHEDULED STEP-UP — Neon is the other,
    # catalogued later. Argon and Carbon double on December 1, 2026 (applied
    # at the November 30, 2026 audit, a day ahead) and the 3.x Flash tier
    # doubled on January 1, 2027; Hydrogen's $1.50/$7.50 is and stays its standard
    # price. The audit that doubled the dated rates had to leave this entry
    # alone, which is what this test exists to catch — and it did.
    config = GOOGLE_MODELS["gemini-4-hydrogen"]
    assert config.model_identifier == "models/gemini-4-hydrogen"
    assert (config.input_cost_hint, config.output_cost_hint) == (1.50, 7.50)
    assert config.cache_read_cost_hint == 0.075


def test_gemini_4_hydrogen_allows_twice_the_output_of_carbon():
    # Hydrogen does NOT share the Gemini 4 non-streaming cap: Google caps each
    # generation segment at 65,536 whether streaming or not and returns a
    # continuation token past it, where Argon and Carbon stop a non-streaming
    # response at 32,768. Assuming family uniformity here would halve the
    # usable output of every Hydrogen call.
    hydrogen = GOOGLE_MODELS["gemini-4-hydrogen"]
    assert hydrogen.maximum_context_tokens == 1048576
    assert hydrogen.maximum_output_tokens == 65536
    assert GOOGLE_MODELS["gemini-4-carbon"].maximum_output_tokens == 32768


def test_hydrogen_and_the_flash_tier_share_token_rates_but_not_the_cache_rate():
    # Since January 1, 2027 both 3.x Flash models charge Hydrogen's $1.50/$7.50,
    # but cached input is 0.1x there and 0.05x on Hydrogen: $0.15 against
    # $0.075. Neither entry may be "corrected" to match the other.
    hydrogen = GOOGLE_MODELS["gemini-4-hydrogen"]
    flash = GOOGLE_MODELS["gemini-3.8-flash"]
    assert hydrogen.input_cost_hint == flash.input_cost_hint
    assert hydrogen.output_cost_hint == flash.output_cost_hint
    assert flash.cache_read_cost_hint == 2 * hydrogen.cache_read_cost_hint


def test_gemini_helium_matches_hydrogen_on_price_and_succeeds_it():
    # ADDED DECEMBER 20, 2026. Helium is Google's named successor to Gemini 4
    # Hydrogen and is priced IDENTICALLY to it on every column, which is the
    # single thing most likely to be "corrected" by a later audit looking for
    # the usual price delta between a model and the one it replaces. There is
    # none: the gain Google claims is roughly 40% fewer output tokens at the
    # same $7.50 per 1M, a token-COUNT difference no ModelConfig can express.
    #
    # The id has NO GENERATION NUMBER on purpose — `gemini-helium`, not
    # `gemini-4-helium` — even though it inherits the Gemini 4 cache ratio and
    # the Gemini 4 Flash slot. The numbered spelling is a 404.
    helium = GOOGLE_MODELS["gemini-helium"]
    hydrogen = GOOGLE_MODELS["gemini-4-hydrogen"]
    assert helium.model_identifier == "models/gemini-helium"
    assert "gemini-4-helium" not in GOOGLE_MODELS
    assert (helium.input_cost_hint, helium.output_cost_hint) == (1.50, 7.50)
    assert helium.cache_read_cost_hint == 0.075
    assert (
        helium.input_cost_hint,
        helium.output_cost_hint,
        helium.cache_read_cost_hint,
    ) == (
        hydrogen.input_cost_hint,
        hydrogen.output_cost_hint,
        hydrogen.cache_read_cost_hint,
    )
    # Hydrogen's window and non-streaming output cap too, NOT Carbon's 32,768.
    assert helium.maximum_context_tokens == 1048576
    assert helium.maximum_output_tokens == 65536
    assert GOOGLE_MODELS["gemini-4-carbon"].maximum_output_tokens == 32768
    # Sampling parameters must not be sent; the reports conflict on whether
    # they are ignored or rejected, and either way the client drops them.
    assert supports_temperature("gemini-helium") is False


def test_hydrogen_is_kept_and_not_treated_as_routed_after_helium():
    # THE REMOVAL THAT MUST NOT HAPPEN. Secondary write-ups describe Helium as
    # having "retired" Hydrogen; what they describe is the Gemini APP picker.
    # On the Gemini API — the surface this catalog's callers reach — Google has
    # published no shutdown date for `gemini-4-hydrogen`, routes it nowhere,
    # and Google Cloud still lists it generally available. So this is NOT the
    # deprecated-with-automatic-routing case that took out gemini-4-argon,
    # gemini-3.7-flash and gemini-3.5-flash, and the entry stays: a request
    # naming the id is still answered by the model the entry describes, at the
    # rates it declares, which is the whole of a ModelConfig's contract.
    assert "gemini-4-hydrogen" in GOOGLE_MODELS
    assert "gemini-4-hydrogen" not in _ROUTED_MODEL_IDS
    # Its own scale is unchanged — Helium's extra `minimal` is not back-ported.
    assert thinking_levels("gemini-4-hydrogen") == ("low", "medium", "high", "xhigh")


def test_gemini_4_argon_is_removed_and_routed_to_carbon():
    # REMOVED ON DECEMBER 7, 2026. Google deprecated the id in its December 3,
    # 2026 changelog and routes it to gemini-4-carbon from December 15, 2026,
    # dropping it from AI Studio's picker on the same date. This is the second
    # deprecated-with-automatic-routing case in this catalog after
    # gemini-3.7-flash and gemini-3.5-flash, and it is handled identically: the
    # ModelConfig goes, because two catalog rows that no request can tell apart
    # is exactly what a routed alias becomes.
    #
    # The three assertions are the three things removal has to get right
    # together, and the previous two Argon tests (pinned $4/$20/$0.20 rates and
    # the 32,768 output cap) are folded into the first of them: the id must
    # stop being a catalog entry, must keep resolving for callers still naming
    # it, and must resolve to CARBON specifically rather than to nothing.
    assert "gemini-4-argon" not in GOOGLE_MODELS
    assert "models/gemini-4-argon" not in {c.model_identifier for c in GOOGLE_MODELS.values()}

    # Still callable, so its sampling parameters must still read as ineffective
    # rather than falling through to the True default for an unknown model —
    # the regression the gemini-3.5-flash removal was written to prevent.
    assert supports_temperature("gemini-4-argon") is False

    # And the thinking scale a routed request actually gets is the target's.
    assert thinking_levels("gemini-4-argon") == thinking_levels("gemini-4-carbon")
    assert thinking_levels("gemini-4-argon") == ("low", "medium", "high")


def test_argons_rates_survive_on_carbon_so_nothing_was_lost_in_the_removal():
    # Argon and Carbon were price-identical, shared the context window, the
    # non-streaming output cap and the thinking scale, which is why the removal
    # could not mis-bill anything — the gemini-3.7-flash case, not the
    # gemini-3.5-flash one. This pins the figures the deleted entry asserted
    # onto the entry that now answers for it, so the December 1, 2026 step-up
    # stays guarded against being un-applied OR applied a second time (a
    # doubling to $8/$40 fails here) now that Argon's own test is gone.
    config = GOOGLE_MODELS["gemini-4-carbon"]
    assert (config.input_cost_hint, config.output_cost_hint) == (4.0, 20.0)
    assert config.cache_read_cost_hint == 0.20
    assert config.maximum_context_tokens == 1048576
    assert config.maximum_output_tokens == 32768


def test_fairwind_gated_cyber_variants_stay_out_of_the_catalog():
    # gemini-3.8-flash-cyber and gemini-4-carbon-cyber-permissive are served
    # only to Google's Fairwind programme, so they would fail for every key
    # this catalog serves — Carbon's own GA does not bring its cyber sibling in.
    assert not any("cyber" in name for name in GOOGLE_MODELS)


# --- thinking levels ---------------------------------------------------------


@pytest.mark.parametrize("name", sorted(GOOGLE_MODELS))
def test_every_catalogued_model_declares_its_thinking_levels(name):
    # A model missing here gets no thinkingLevel sent, which on 3.1 Pro or
    # Hydrogen means full-depth thinking whatever `effort` says.
    levels = thinking_levels(name)
    assert levels, f"{name} has no thinking levels"
    assert set(levels) <= set(THINKING_LEVELS)
    assert list(levels) == sorted(levels, key=THINKING_LEVELS.index)


@pytest.mark.parametrize(
    "model, expected",
    [
        # What Kopperfield's panel reader calls: the preview id resolves to
        # 3.1 Pro, which has no `minimal`.
        ("gemini-3.1-pro-preview", ("low", "medium", "high")),
        ("models/gemini-3.1-pro", ("low", "medium", "high")),
        # Routed ids take the scale of the model that answers them. Argon is
        # one since December 7, 2026, and Carbon's scale is the same
        # LOW/MEDIUM/HIGH its own entry declared, so these expectations did not
        # change when the entry was removed — only the path that produces them.
        ("GEMINI-4-ARGON", ("low", "medium", "high")),
        ("gemini-3.7-flash", ("low", "medium", "high")),
        ("gemini-3.5-flash", ("minimal", "low", "medium", "high")),
        # Release suffixes name the same model, routed ids included.
        ("gemini-3.1-pro-001", ("low", "medium", "high")),
        ("gemini-4-argon-latest", ("low", "medium", "high")),
        ("gemini-3.1-pro-preview-customtools", ("low", "medium", "high")),
        ("gemini-3.5-flash-preview-09-2026", ("minimal", "low", "medium", "high")),
    ],
)
def test_thinking_levels_resolve_aliases_previews_and_routed_ids(model, expected):
    assert thinking_levels(model) == expected


@pytest.mark.parametrize(
    "model",
    [
        # Contains a catalog name but takes only minimal/high: a substring
        # match would hand it `low`, which is a 400.
        "gemini-3.1-flash-lite-image",
        # A preview tag that is not a date or `customtools` may be another
        # model with its own scale.
        "gemini-3.6-flash-preview-tts",
        "gemini-9-unknown",
        "",
    ],
)
def test_uncatalogued_models_have_no_thinking_levels(model):
    assert thinking_levels(model) == ()


def test_xhigh_and_minimal_are_per_model_and_only_helium_takes_both():
    # `xhigh` is NOT a Gemini 4 family trait and this assertion is the guard
    # against assuming it is: Hydrogen and Neon take it, Carbon and Argon
    # return a 400 on it. Neon is the one most likely to be got wrong, because
    # it is DERIVED FROM CARBON and still follows Hydrogen here — so a reviewer
    # reasoning from lineage rather than from the model guide would put it on
    # Carbon's three-level scale and silently drop a level the model accepts.
    #
    # GEMINI HELIUM (December 18, 2026) BROKE THE OTHER HALF OF THIS TEST,
    # which is why it is no longer named "only Hydrogen and Neon". It keeps
    # Hydrogen's `xhigh` AND restores `minimal`, which every Gemini 4 model
    # rejects with a 400 — so it is the first model in this catalog to take
    # BOTH ENDS of the scale, and the old assertion that `minimal` belongs to
    # the Flash-Lite tier alone is now false. The two ends are tracked
    # separately below precisely so the next model that takes one but not the
    # other fails here instead of being absorbed into a family rule.
    takes_xhigh = {name for name in GOOGLE_MODELS if "xhigh" in thinking_levels(name)}
    assert takes_xhigh == {"gemini-helium", "gemini-4-hydrogen", "gemini-4-neon"}

    takes_minimal = {name for name in GOOGLE_MODELS if "minimal" in thinking_levels(name)}
    assert takes_minimal == {
        "gemini-helium",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    }

    # Helium is the intersection, and the only member of it.
    assert takes_xhigh & takes_minimal == {"gemini-helium"}
    assert thinking_levels("gemini-helium") == (
        "minimal", "low", "medium", "high", "xhigh",
    )

    # `minimal` is still a 400 across Gemini 4 and on 3.1 Pro / 3.8 Flash.
    # Helium restoring it does NOT make it a family trait to assume.
    for name in ("gemini-3.1-pro", "gemini-3.8-flash", "gemini-4-argon", "gemini-4-carbon",
                 "gemini-4-neon", "gemini-4-hydrogen"):
        assert "minimal" not in thinking_levels(name)


@pytest.mark.parametrize(
    "model, effort, expected",
    [
        ("gemini-3.1-pro", "medium", "medium"),
        ("gemini-3.1-pro", "minimal", "low"),  # below the scale: its floor
        ("gemini-3.1-pro", "none", "low"),
        ("gemini-3.6-flash", "none", "minimal"),
        ("gemini-3.1-pro", "xhigh", None),  # above the scale: not sent
        ("gemini-3.1-pro", "max", None),
        ("gemini-9-unknown", "low", None),  # uncatalogued: not sent
        ("gemini-3.1-pro", None, None),
        ("gemini-3.1-pro", " Medium ", "medium"),  # a stored value, normalised
    ],
)
def test_thinking_level_for_maps_effort_onto_the_scale(model, effort, expected):
    assert thinking_level_for(model, effort) == expected


def test_max_output_tokens_map_covers_every_catalogued_model():
    """This map fails the OPPOSITE way round from Anthropic's and OpenAI's,
    and it is the dangerous direction: `default` is 65536 while Carbon and
    Argon cap a non-streaming response at 32768, so a model of that kind
    added without a key is advertised ABOVE its real ceiling and requests the
    UI permits come back as provider 400s rather than as short answers. The
    shared helper carries the rest of the reasoning.
    """
    assert_output_cap_map_matches_catalog(
        GOOGLE_MODELS, GOOGLE_PARAMETERS, "max_output_tokens"
    )


def test_only_gemini_4_models_bill_cache_writes():
    # From January 12, 2027 Google charges 1.25x input to write the prompt
    # cache on the Gemini 4 line. Helium counts as Gemini 4 here: Google lists
    # it with them. Gemini 3 and earlier keep free writes.
    billed = {name for name, config in GOOGLE_MODELS.items() if config.cache_write_cost_hint}
    assert billed == {"gemini-helium", "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen"}
    for name, config in GOOGLE_MODELS.items():
        assert bills_cache_writes(name) == (name in billed), name
        assert bills_cache_writes(config.model_identifier) == (name in billed), name
        if name in billed:
            assert config.cache_write_cost_hint == pytest.approx(config.input_cost_hint * 1.25)
    assert not bills_cache_writes("not-in-catalog")
    # A routed id is billed as the model that answers it.
    assert bills_cache_writes("gemini-4-argon")
    assert bills_cache_writes("gemini-4-neon-preview")
    assert not bills_cache_writes("gemini-3.7-flash")
