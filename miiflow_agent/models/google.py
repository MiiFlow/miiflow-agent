"""Google Gemini model configurations."""

import re
from typing import Dict, Optional

from .effort import normalize_effort
from .base import ModelConfig, ParameterConfig, ParameterType

# All Gemini models use max_output_tokens.
#
# Sampling parameters (temperature / top_p / top_k) are DEPRECATED from Gemini
# 3.6 Flash and Gemini 3.5 Flash-Lite onward: the API accepts them and silently
# IGNORES them — no error, no warning — so a value set here would look applied
# while changing nothing. Only 3.1 Pro and 3.1 Flash-Lite still honour them;
# Gemini 3.5 Flash used to be the third, and its removal (see below) leaves the
# 3.1 pair as the last models here that a temperature actually reaches. Google's replacement knob is `thinking_level`, which
# GeminiClient sends from its `effort` (see `thinking_levels` below for the
# per-model scale). Note the scale itself changed: 3.8 Flash
# documents LOW/MEDIUM/HIGH with MEDIUM as the default, dropping the `minimal`
# level the earlier generations offered, and Gemini 4 Carbon keeps that scale —
# `minimal`, `xhigh` and `max` are all a 400 there.
#
# Gemini 4 Carbon is in this set for the same reason the Flash models are, but
# it is NOT silent about everything: `thinking_budget` — which the 3.1 Pro
# generation takes — returns a 400 on Carbon rather than being ignored. The set
# only governs the three sampling parameters, so that one is called out in the
# Carbon entry's description instead of being inferred from membership here.
# `gemini-4-argon` behaved identically and is STILL IN THIS SET although its
# catalog entry was removed on December 7, 2026: it is deprecated-and-routed,
# not retired, so a request naming it still succeeds and its sampling
# parameters still do not take effect. See the removal note below.
#
# THE LAST TWO ARE NOT IN `GOOGLE_MODELS` AND MUST STAY HERE ANYWAY. Google
# deprecated gemini-3.7-flash and gemini-3.5-flash on October 8, 2026 and
# routes them to 3.8 Flash and 3.6 Flash (see the removal note below), so both
# ids remain CALLABLE — a request naming one succeeds. `supports_temperature()`
# defaults to True for a model it does not recognise, so dropping them from
# this set along with their catalog entries would flip them from False to True
# and make GeminiClient start sending a `temperature` that the model answering
# the request ignores: precisely the silent no-op this set exists to prevent.
# For gemini-3.5-flash that is also a correction — its catalog entry declared
# supports_temperature=True, which stopped being right the moment its requests
# began being served by 3.6 Flash. Read this set as "ids whose sampling
# parameters do not take effect", which is a superset of the catalog.
_NO_SAMPLING_PARAMS = {
    # Gemini Helium (December 18, 2026). THE EVIDENCE HERE IS WEAKER THAN FOR
    # EVERY OTHER ID IN THIS SET and the reports conflict: one write-up has the
    # legacy sampling fields raising a parameter error on `gemini-helium`,
    # another has temperature and top_p ignored in the usual way but `top_k`
    # returning a 400. Membership is correct under either reading, because the
    # only thing it does is stop the client sending them — and the two readings
    # differ only in whether sending one is a silent no-op or a failed request.
    # See the December 20, 2026 audit note above GOOGLE_MODELS.
    "gemini-helium",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    # Deprecated and auto-routed; not catalogued, still callable.
    "gemini-4-argon",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
}

# REMOVED ON DECEMBER 7, 2026: gemini-4-argon. Google deprecated it in the
# Gemini API changelog dated December 3, 2026 and handles it exactly as it
# handled 3.7 Flash and 3.5 Flash below — it does NOT reject the id, it SILENTLY
# ROUTES it: from DECEMBER 15, 2026 an API request naming `gemini-4-argon` is
# answered by `gemini-4-carbon`, billed at Carbon's rates, and the id stops
# being selectable in Google AI Studio on the same date. So the rule the
# October 26 note states — "treat deprecated with automatic routing as grounds
# for removal, not for a legacy note" — applies unchanged, and this is its
# second application rather than a new judgement.
#
# WHY IT IS REMOVED EVEN THOUGH NOTHING MIS-BILLS. This is the gemini-3.7-flash
# case, not the gemini-3.5-flash one: Argon and Carbon are price-identical
# ($4/$20 with $0.20 cache reads since the December 1, 2026 step-up both ids
# shared), share the 1,048,576 context window, the 32,768 non-streaming output
# cap and the LOW/MEDIUM/HIGH thinking scale, so no cost or limit in the entry
# was wrong at request time. What the entry was, once routing starts, is a
# no-op alias for gemini-4-carbon: two catalog rows no request can tell apart.
# ONE BEHAVIOURAL DIFFERENCE SURVIVES THE ROUTING and is the reason this is
# worth more than a one-line deletion: Google's changelog says Carbon "can spend
# more thinking tokens on complex tasks" than Argon did. Thinking tokens bill as
# output, so a workload pinned to this id keeps its per-token rate and can still
# see its output bill and latency rise on December 15 without changing a line of
# its own code. That is a consumer-visible change this catalog cannot express in
# a ModelConfig at all — the rates and caps are identical — which is a further
# reason to point callers at the real id rather than keep an alias that hides it.
#
# THE TIMING IS DELIBERATE AND SO IS THE 8-DAY LEAD. This removal lands 8 days
# BEFORE the December 15 routing date, where the October 26 removals both landed
# after their routing had begun. The id is therefore still a distinct, directly
# served model for those 8 days, and nothing breaks either way: the entry's
# figures are already Carbon's, so a request in the gap is costed correctly by
# the Carbon entry it is now directed to. Removing ahead of the date rather than
# after it is the safer order here because the alternative leaves a window in
# which this catalog advertises a model id that Google has published as going
# away, and the "WHAT REMOVING AN ENTRY HERE DOES NOT REACH" note below applies
# in full: a consumer persisting its own copy of this catalog needs its own
# reconciliation pass, which lead time helps rather than hinders.
#
# Callers naming the id were repointed to gemini-4-carbon in the same change.
# `gemini-4-argon` stays in `_NO_SAMPLING_PARAMS` (it is still callable, and its
# sampling parameters still do not take effect) and gains a `_ROUTED_MODEL_IDS`
# entry so `thinking_levels()` answers with Carbon's scale, which is the scale
# that actually applies to a routed request. It is dropped from
# `_THINKING_LEVELS_BY_MODEL`, where routed ids do not belong.
#
# REMOVED ON OCTOBER 26, 2026: gemini-3.7-flash and gemini-3.5-flash. Google
# deprecated both on October 8, 2026 and does NOT reject them — it SILENTLY
# ROUTES them: a `gemini-3.7-flash` request is served by gemini-3.8-flash, and a
# `gemini-3.5-flash` request by gemini-3.6-flash. Neither is selectable in AI
# Studio any more. They were removed rather than marked legacy because a
# ModelConfig's whole contract is "this id gets you this model at these rates",
# and for these two ids that contract is now false in a way no description can
# repair:
#   * gemini-3.5-flash was carried at $1.50/$9.00 with supports_temperature=True.
#     Both are wrong at request time. The request is answered by 3.6 Flash, which
#     bills $0.75/$3.75 and ignores sampling parameters — so the entry overstated
#     cost by 2x input / 2.4x output, and the ONE reason its description gave for
#     keeping it ("the last Flash generation to honour temperature/top_p/top_k")
#     described a model the caller cannot reach.
#   * gemini-3.7-flash was priced identically to its routing target, so nothing
#     mis-billed, but the entry was a no-op alias for gemini-3.8-flash: two
#     catalog rows that cannot be told apart by any request.
# This is a different case from the retired models further down, and a WORSE one
# for a catalog to carry: a retired id fails loudly, while a routed id succeeds
# and quietly bills at another model's rates. Treat "deprecated with automatic
# routing" as grounds for removal, not for a legacy note. Callers that named
# either id were moved to gemini-3.8-flash in the same change; 3.6 Flash stays
# because Google did not deprecate it and it is now 3.5 Flash's routing target.
#
# WHAT REMOVING AN ENTRY HERE DOES NOT REACH. Deleting a routed id stops THIS
# catalog advertising a wrong price, and that is all it can do. A consumer that
# PERSISTS a copy of this catalog — a model row in its own database, referenced
# by stored user or workflow config — still holds the old id at the old rate
# after an entry disappears, and removal does not repoint those references. The
# effect is a split bill: Google re-rates the request to whatever it routed to
# (3.6 Flash's $0.75/$3.75 for a 3.5 Flash call), while the consumer keeps
# metering its own stored rate ($1.50/$9.00), over-charging. Anything that
# mirrors this catalog therefore needs its own reconciliation step when a
# routed id is dropped; that is the consumer's layer, not this file's, so it is
# deliberately not described here — a consuming application documents the gap
# on its own deactivation path, where a rename cannot leave this file stale.
# Nothing about this is specific to these two ids — it applies to every
# removal — and whether any live row anywhere references either id is
# unverified.
#
# Deliberately absent: gemini-3.8-flash-cyber. It is the same core model behind
# a restricted access envelope — trusted defenders admitted to Google's Fairwind
# programme, with no self-serve route — so it would fail for every key this
# catalog serves. Same reasoning as gpt-5.6-cyber in the OpenAI catalog.
#
# Also deliberately absent, all released September 15, 2026: gemini-3.8-live and
# gemini-3.8-live-extended-thinking (native speech-to-speech over the Live API's
# WebSocket, billed per MINUTE — $0.005/min in, $0.018/min out) and
# gemini-3.5-transcribe (a dedicated speech-to-text model). None of them takes a
# generateContent request or has per-token prices, so a ModelConfig — whose whole
# contract is per-token pricing plus a token_param_name — cannot describe them.
# Same reasoning as gpt-live-1 in the OpenAI catalog. gemini-omni-1.1-flash (GA
# September 2026) is excluded for the same reason: it is a video generation and
# editing model billed per second of video, not per token.
#
# Also deliberately absent: the Nano Banana image models (gemini-nano-banana-3,
# gemini-nano-banana-2.1, gemini-3.1-flash-image, gemini-3.1-flash-lite-image,
# gemini-3-pro-image).
# They output images, billed per image token at a different rate from their
# text and thinking tokens, which a text ModelConfig cannot describe. miiflow-web
# catalogs them with their rates in server/core/gemini_image_models.py.
#
# gemini-4-argon is NO LONGER ABSENT. Three audits tracked it as announced
# (September 30, 2026) but Fairwind-only and uncallable with an ordinary key;
# it went generally available on October 13, 2026 with the stable model id
# `gemini-4-argon`, and it is catalogued below as the first entry. [NO LONGER
# TRUE AS OF THE DECEMBER 7, 2026 AUDIT: Google deprecated the id on
# December 3, 2026 and routes it to gemini-4-carbon from December 15, so the
# entry was REMOVED. See the removal note below. Read this paragraph as the
# October 30, 2026 record of its arrival, not as current.] It is not on
# the Gemini API free tier or the AI Pro plan in AI Studio, but a paid API key
# reaches it, which is the bar every other entry here is held to.
#
# Two things about it that a flat ModelConfig cannot say, both of which the
# entry's description repeats for the reader who never gets here:
#   * ITS PRICE STEPPED UP ON DECEMBER 1, 2026, AND THE STEP-UP IS ALREADY
#     APPLIED. $2/$10 per 1M input/output with cached input at $0.10 ran through
#     November 30, 2026; from December 1 the rates are $4/$20 with cached input
#     at $0.20, and the November 30, 2026 audit wrote those figures into the
#     hints below for this model and for Carbon. DO NOT DOUBLE THEM AGAIN: the
#     instruction this bullet used to carry ("an audit after November 30 must
#     double all three") has been DISCHARGED, and acting on it a second time
#     would bill Argon and Carbon at $8/$40. The remaining caveat runs the other
#     way — the hints are standard rates, so a cost reconstructed for traffic
#     dated on or before November 30, 2026 must HALVE them. Note the MECHANISM
#     differed by platform while the promotion ran, and only the first-party rate
#     is what this catalog serves: on the Gemini API it was introductory pricing
#     (the $2 was the price), while Vertex billed the $4 list rate and returned
#     50% as credits, so a Vertex-sourced invoice for that period will not show
#     $2 per 1M at all.
#   * MAX OUTPUT IS THREE NUMBERS, and the one this catalog carries is the
#     SMALLEST. A non-streaming direct-HTTP request returns at most 32,768
#     output tokens — down from 65,536 on Gemini 3.x, and what Argon's own
#     Models API entry reports as `outputTokenLimit`; streaming reaches 65,536;
#     and only "long decode" — setting max_output_tokens above the cap and
#     following `continuation_token` across requests, automatic in the Google
#     GenAI SDK and manual over raw REST — reaches the 1,048,576 the headlines
#     quote. `maximum_output_tokens` is 32,768 because GeminiClient's
#     non-streaming path IS a non-streaming direct-HTTP POST to
#     `:generateContent` (providers/gemini_client.py), so 65,536 would be a
#     ceiling this code cannot reach: a maxOutputTokens above 32,768 with no
#     continuation token is reported to 400 there. Under-promising costs a
#     streaming caller some headroom; over-promising fails the request. The 1M
#     figure is the shared context window, which input, thinking and output all
#     draw from, not a per-request output allowance.
# Explicit context caching is NOT supported on Argon (implicit only, 6,144-token
# minimum), so the cache-read rate below applies to cache hits Google decides on
# rather than to a prefix this code pins.
#
# Argon also settles the question the gemini-3.1-pro entry below spent three
# audits tracking: Gemini 4 now exists, with a name, a price and a context
# window, and 3.1 Pro is no longer the Pro tier by default.
#
# Still deliberately absent from the Gemini 4 line: gemini-4-argon-cyber-permissive,
# which the Vertex pricing table lists beside Argon at the post-introductory
# $4/$20 (the promotion explicitly does not apply to it). It is the same core
# model without the cyber guardrails, served to Fairwind-programme defenders
# only, so it would fail for every key this catalog serves — the same reasoning
# as gemini-3.8-flash-cyber above and gpt-5.6-cyber in the OpenAI catalog.
#
# RESOLVED ON NOVEMBER 16, 2026 — CARBON IS NOW CATALOGUED. The block that
# follows is the reasoning that kept it OUT through four audits, kept because it
# is the worked example of this file's add rule (callability, not a published
# price) and because its re-check trigger is what eventually caught the change.
# Read it as history; the exclusion it argues for no longer applies.
# Formerly: also deliberately absent, and NEW at the October 30, 2026 audit:
# GEMINI 4 CARBON, announced October 28-30, 2026 as Google's newest frontier model, for
# coding and cybersecurity. It is genuinely ahead of Argon and not merely
# newer — Artificial Analysis put it top of its Intelligence Index v5, above
# every model in this catalog — which is why the Argon entry below says a more
# capable Google model exists rather than claiming Argon is the best there is.
# That ranking is a third-party measurement and is deliberately recorded HERE
# rather than in Argon's `description`, which renders as a subtitle in the
# model picker: a user choosing a model needs to know which one to pick, not
# how this catalog reasons about an id it cannot call, and a leaderboard
# position goes stale faster than anything else on this page. It is not catalogued because it is not callable:
# access is limited to selected defenders in the same Fairwind programme, whose
# members pass background checks, must use phishing-resistant MFA, may only
# extend access to internal security, incident-response or penetration-testing
# teams, and may not share or resell it. Google has published no date for
# developers, businesses or consumers and no first-party rate card — the
# introductory figures circulating rest partly on Google's internal
# measurements, and the model cannot yet be exercised through a public API — so
# an entry here would 404 for every key this catalog serves AND carry a price
# nobody can verify. Watch for it on the ARGON PRECEDENT rather than on an
# announcement: Argon was Fairwind-only from September 30 and opened to the paid
# developer API on October 13, about two weeks later, so the next audit should
# re-check Carbon rather than assume the gate holds. Also out of scope and not a
# gap: Genie 4 (October 27, 2026) is a world model, not a text LLM, and
# gemini-nano-banana-2.1 (October 6, 2026) is image generation — neither takes
# the generateContent request shape a ModelConfig here describes.
#
# PRICES HERE ARE STANDARD (pay-as-you-go) RATES, never the batch rate. Google
# runs the Batch API at a flat 50% off input and output for every model, so each
# published price has a halved twin that looks like a plausible standard rate and
# is not one. The September 30, 2026 audit recorded exactly that mistake:
# gemini-3.5-flash (since removed) was carried at $0.75/$4.50, which was its
# batch rate, and that was read as evidence Google had cut the model from
# $1.50/$9.00. Google had not, and the entry under-stated its cost by half. The
# trap outlives the model: every entry here still has a halved twin, and the
# Flash tier's $0.75/$3.75 is especially easy to confuse with the $1.50/$7.50
# standard rate's batch price. If a "price cut" is only ever half the previous
# figure, check the batch column before believing it.
#
# Cached-input rates are now wired for every model here (the October 5, 2026
# audit; previously only gemini-3.5-flash carried one, which billed every other
# model's cached tokens at the full input rate). They were second-hand when
# written — quotations of the pricing table, cross-checked against the 0.1x
# ratio the catalog already knew — and the October 12, 2026 audit CONFIRMED
# every one of them against the primary source, and Vertex AI's global
# standard-tier column matched this file exactly, input, output and cached input
# alike — $0.75/$3.75/$0.075 on the Flash models, $0.30/$2.50/$0.03 on 3.5
# Flash-Lite, $2/$12/$0.20 under 200K and $4/$18/$0.40 above it on 3.1 Pro, and
# $0.25/$1.50/$0.025 on 3.1 Flash-Lite. Read the GLOBAL column: Vertex adds 10%
# for non-global endpoints and Batch halves everything again, so one page shows
# three plausible-looking rate sets per model.
# A NOTE ON REACHING THE PRIMARY SOURCE, because it has changed and the next
# audit should not waste calls rediscovering it: ai.google.dev is not resolvable
# from this environment, and on October 26, 2026 cloud.google.com — which the
# October 12 and 19 audits read the Vertex table from — served the pricing page
# as an empty shell with no table in it. That audit therefore confirmed Google's
# model lifecycle facts (the two deprecations and their routing targets) from
# Google's own Gemini API changelog and deprecations page as quoted in search
# results, NOT by reading either page directly, and it did not re-verify the
# per-token rates against a first-party table at all. The rates above are
# carried forward on the October 19 confirmation. Treat them as confirmed as of
# that date and re-verify when a first-party page is reachable again.
# Two caveats a flat hint cannot express: the three Flash models' $0.075 is the
# same INTRODUCTORY rate their input price is, and doubles to $0.15 on January 1,
# 2027 alongside it; and gemini-3.1-pro's $0.20 is the under-200K tier, $0.40
# above it, mirroring its tiered input price. Google also bills cache STORAGE per
# token-hour ($0.50/1M/hour on the Flash tier through December 31, 2026, $1.00
# after; $4.50 on 3.1 Pro), which has no field in ModelConfig at all and is
# therefore not captured here — explicit caching costs more than these rates say.
# The October 19, 2026 audit re-read the same Vertex table and found all seven
# of those models unchanged, and added gemini-4-argon's row to the list it
# confirms: $2/$10/$0.10 global standard through November 30, 2026.
# The October 26, 2026 audit found no new Gemini model and no price change, and
# removed gemini-3.7-flash and gemini-3.5-flash for the routing reason recorded
# above. The October 30, 2026 audit found no price change and no change to any
# model's availability, deprecation or retirement status, and no new CALLABLE
# model: Gemini 4 Carbon shipped in that window but is Fairwind-gated, and is
# excluded with its reasoning and its re-check trigger recorded above. Argon
# remains the frontier model a paid API key can reach.
# ONE DATED PRICE STEP-UP IS STILL PENDING IN THIS FILE, down from two. Argon's
# and Carbon's $2/$10/$0.10 became $4/$20/$0.20 on December 1, 2026 and IS
# APPLIED (November 30, 2026 audit) — that one is DONE and must not be applied
# twice. What remains is the Flash tier's introductory rate (3.8 Flash and 3.6
# Flash), which doubles from $0.75/$3.75 to $1.50/$7.50 on January 1, 2027 and
# is NOT yet applied. An audit that runs after that date and changes nothing
# there leaves every affected request billing at half its real cost; an audit
# that re-applies the December 1 step-up bills Argon and Carbon at double.
# How far out the remaining one is is stated once in the dated block below
# rather than here, so the two places cannot drift apart.
# The NOVEMBER 2, 2026 audit found no new callable model, no price change, and
# no change to any model's availability, deprecation or retirement status. It
# DID run the Carbon re-check this file asked for on the Argon precedent, and
# THE GATE HAS NOT OPENED: Gemini 4 Carbon is still Fairwind-only, still has no
# published API model id, and still appears on neither the Gemini API pricing
# page nor the changelog, so it stays excluded on the same reasoning as before.
# Argon remains the frontier model a paid API key can reach. Neither first-party
# page became readable in this window — ai.google.dev still does not resolve and
# cloud.google.com still serves the pricing page as a shell with no table — so
# the rates below are still carried on the October 19 confirmation, now two
# weeks stale. Argon's December 1 step-up is four weeks out — but it is NOT the
# nearest date in this file any more: the possible November 19 retirement below
# would land before it. (SUPERSEDED on November 4, 2026: that last sentence was
# written while November 19 was an unverified retirement of a catalogued model.
# It is now known to be an Agent Platform date that leaves this catalog's
# entries untouched — see the next block, which owns the nearest-date claim.)
#
# THE NOVEMBER 4, 2026 AUDIT RESOLVED THE NOVEMBER 19 SIGNAL, and the answer is
# that it is REAL BUT NOT OURS. The Nov 2 audit recorded, as an unverified
# third-party tracker claim, that gemini-3.6-flash retires on NOVEMBER 19, 2026
# with gemini-3.8-flash as the replacement. That date is genuine and it is
# Google's own — but it belongs to the GEMINI ENTERPRISE AGENT PLATFORM (the
# Vertex-side product), whose model-lifecycle and per-model pages both carry it,
# and the Agent Platform's own wording is that "models may remain accessible
# through the Gemini API after these dates have passed". On the GEMINI
# DEVELOPER API — which is the API this catalog serves, and the reason every
# entry's `model_identifier` is a `models/...` id posted to `:generateContent`
# — the deprecations page lists gemini-3.6-flash with a July 21, 2026 release
# date and "No shutdown date announced". Firebase AI Logic's model table states
# the split in one row: Agent Platform November 19, 2026, Developer API "to be
# determined".
#
# SO THE ENTRY STAYS, and the distinction is the whole reason why. Treating a
# Vertex/Agent-Platform retirement as a Developer API one would have dropped a
# model that is still served, still priced and — critically — STILL A ROUTING
# TARGET: a `gemini-3.5-flash` request is what Google silently serves from this
# entry (see its description), so removing it would have broken that chain for
# no reason. This is the mirror image of the Haiku 4.5 lesson in the Anthropic
# file, where a CONSUMER-surface removal was not an API retirement: read every
# date against the platform it was published for before acting on it.
#
# WHAT WOULD MAKE IT ACT-ON-ABLE is a shutdown date on the Gemini API
# deprecations page itself. When one appears, re-pointing THIS CATALOG is cheap:
# 3.6 and 3.8 Flash are priced identically ($0.75/$3.75/$0.075) and share a
# parameter contract, so swapping the entry is an id change, not a re-costing.
# THE REST OF IT IS NOT CHEAP, because of that routing chain: retiring 3.6
# breaks what `gemini-3.5-flash` resolves to as well, and any persisted row
# still pointing at either id has to be repointed or have its `PricingConfig`
# retired — `server/workflow/commands/import_llm_models_from_providers.py` calls
# a routed id the dangerous kind to deactivate, because deactivating one quotes
# a stale rate against what is actually charged. Budget for that, not just for
# the swap.
#
# Also dated November 17, 2026 and deliberately NOT a concern here: Google's
# deprecations page shuts down several Gemini 3.x PREVIEW TTS and Live models
# that day. None of them is catalogued below, and none could be: the Live models
# are excluded on the per-minute-billing reasoning recorded above, and the TTS
# models are excluded for the same structural reason without being named there —
# a speech model takes no generateContent request and has no per-token
# input/output pair, which is the whole contract a ModelConfig expresses. So
# that date needs no action in this file.
#
# NOVEMBER 4, 2026 AUDIT, otherwise: no new callable model, no price change, and
# no change to any catalogued model's availability. The Carbon re-check this
# file asks for on the Argon precedent was run again and THE GATE IS STILL
# SHUT (see the Carbon note above). Argon's December 1 step-up is 27 days out
# and the Flash tier's January 1 step-up 58 days out; with the November 19 date
# resolved as Agent-Platform-only, DECEMBER 1 IS NOW THE NEAREST DATE AFFECTING
# A CATALOGUED ENTRY — which is the claim this block owns, and the only one an
# audit should act on. Two earlier November dates are written into this file and
# neither is one: November 17 retires preview TTS and Live models that are not
# catalogued, and November 19 retires gemini-3.6-flash from the Agent Platform
# while leaving the Gemini API entry below served and priced. Neither first-party rate table became readable in this window:
# ai.google.dev still does not resolve, and cloud.google.com now 301s its
# pricing and model-lifecycle paths to docs.cloud.google.com, which the egress
# proxy refuses with a 403 — so the per-token rates below are still carried on
# the October 19 confirmation, now sixteen days stale. The lifecycle facts above
# were confirmed from Google's own Agent Platform, Gemini API deprecations and
# Firebase AI Logic pages as quoted in search results, not by reading them.
#
# NOVEMBER 9, 2026 AUDIT: no new callable model, no price change, and no change
# to any catalogued model's availability, deprecation or retirement status. The
# CARBON RE-CHECK this file asks for on the Argon precedent was run a third time
# and THE GATE IS STILL SHUT: as of November 3, 2026 Gemini 4 Carbon reaches
# only US government pre-release testers and a subset of Fairwind defenders, and
# it is absent from the Gemini API, AI Studio, the Gemini app and the Agent
# Platform alike. What DID change is that its rate card is now public — $2/$10
# introductory, $4/$20 after, the same pair as Argon — while Google still gives
# developers only "as soon as possible" with no date. A published price is
# therefore again NOT an add trigger, for the same reason it is not one for
# gpt-6-cyber in the OpenAI file: a priced id nobody can call is a 404 with a
# number attached. Argon remains the frontier Google model a paid API key can
# reach, and the Argon precedent (Fairwind-only September 30, paid API October
# 13) still says to keep re-checking rather than assume the gate holds.
#
# RESOLVED ON NOVEMBER 16, 2026 — THE LEAK BELOW BECAME GEMINI 4 HYDROGEN,
# released November 12, 2026 and catalogued as its own entry. The block is kept
# because its reasoning was correct at the time and its instruction (a new Flash
# model is a NEW entry, not an edit to 3.8 Flash's) is what was followed.
# Formerly: a Gemini 4 Flash leak is circulating and must not be pre-catalogued.
# Reporting on November 8, 2026 names a Gemini 4 Flash — codenames "Hydrogen"
# and "Hyperion" — with a November 18 release date, and is explicit that GOOGLE
# HAS ANNOUNCED NOTHING: the name is inferred and the date traces to unsourced
# posts on X. There is no model id, no price and no changelog entry.
# gemini-3.8-flash (September 2, 2026) is still the current Flash model on
# Google's own changelog, so both Flash entries below stay exactly as they are.
# If a 4 Flash does land it is a NEW entry rather than an edit to either of
# theirs — and note it would arrive one day before the November 19
# Agent-Platform retirement of gemini-3.6-flash, which is a coincidence of dates
# and not a migration path.
#
# ONE GOOGLE RELEASE DID LAND IN THIS WINDOW AND IT IS OUT OF SCOPE:
# gemini-omni-1.2-flash went generally available on November 5, 2026 (clips up
# to 15 seconds, from 10). It is excluded on exactly the reasoning recorded
# above for gemini-omni-1.1-flash — it is video generation, billed per second of
# output, $0.07/s at 720p, 30% below 1.1 Flash's rate — and it is worth naming
# because its rate card now ALSO quotes per-token figures ($1.50 per 1M input,
# $12 per 1M video-output tokens, metered at 5,792 tokens per second of 720p),
# which is precisely the shape that makes a video model look catalogue-able. It
# is not: an output_cost_hint multiplied by text output tokens describes nothing
# about a 15-second clip, and the model does not take the generateContent text
# request shape a ModelConfig here expresses. Same trap as 1.1 Flash, one step
# more convincing than last time.
#
# DECEMBER 1 IS STILL THE NEAREST DATE AFFECTING A CATALOGUED ENTRY, now 22 days
# out: Argon's $2/$10/$0.10 becomes $4/$20/$0.20, and an audit that runs after
# it without doubling all three leaves every Argon request billing at half cost.
# [DISCHARGED at the November 30, 2026 audit — the doubling this paragraph asks
# for is APPLIED. Do not act on it again; see the November 30 block below.]
# The Flash tier's January 1, 2027 step-up is 53 days out. The two November
# dates written into this file remain not-ours — November 17 retires preview
# TTS and Live models that are not catalogued, and November 19 retires
# gemini-3.6-flash from the Agent Platform while leaving the Gemini API entry
# below served and priced.
#
# SOURCING IS UNCHANGED AND NOW THREE WEEKS STALE ON RATES: ai.google.dev still
# does not resolve from this environment and cloud.google.com still 301s its
# pricing paths to docs.cloud.google.com, which the proxy refuses with a 403, so
# the per-token rates below are still carried on the October 19 first-party
# confirmation. Everything this audit asserts about availability and about the
# Carbon gate comes from search results quoting Google's own changelog, pricing
# and model pages rather than from reading them.
# THE NOVEMBER 16, 2026 AUDIT ADDED TWO MODELS, and both were things this file
# had spent earlier audits explicitly declining to pre-catalogue. They are now
# callable, so they are in:
#
#   * GEMINI 4 CARBON (`gemini-4-carbon`), generally available on the PAID
#     Gemini API on November 10, 2026. The Carbon re-check this file has asked
#     for on the Argon precedent since October 30 was run a fourth time and THE
#     GATE HAS OPENED. The precedent held almost exactly: Argon went
#     Fairwind-only to paid API in about two weeks, Carbon took thirteen days
#     from its October 28 announcement to GA. It is Google's frontier model and
#     is now the strongest thing in this catalog, which is why the Argon entry
#     below is demoted to legacy rather than left as "the one to pick for hard
#     work". Note what was NOT the add trigger: Carbon's rate card went public
#     at the November 9 audit and that audit correctly refused to add it, on the
#     grounds that a priced id nobody can call is a 404 with a number attached.
#     Callability is the trigger. Keep applying that to gpt-6-cyber and the
#     cyber-permissive variants.
#
#   * GEMINI 4 HYDROGEN (`gemini-4-hydrogen`), released November 12, 2026 as
#     the Gemini 4 Flash tier, superseding gemini-3.8-flash. THE NOVEMBER 9
#     AUDIT CALLED THIS A LEAK AND REFUSED TO PRE-CATALOGUE IT, which was the
#     right call on the evidence it had (no model id, no price, no changelog
#     entry, a date traced to unsourced posts) and the prediction was close but
#     not right: the leak said "Gemini 4 Flash" on November 18, and what shipped
#     was named Hydrogen on November 12. Both halves of that audit's reasoning
#     are worth keeping: do not pre-catalogue an unannounced model, AND when one
#     lands it is a NEW ENTRY rather than an edit to the entry it supersedes
#     — which is how this was done, with gemini-3.8-flash kept and re-described.
#
# HYDROGEN IS NOT A SMALLER CARBON, and three of its properties break patterns
# the rest of the Gemini 4 line established. An audit that assumes family
# uniformity gets all three wrong:
#   * ITS NON-STREAMING MAX OUTPUT IS 65,536, NOT 32,768. Argon and Carbon both
#     cap a non-streaming direct-HTTP response at 32,768; Hydrogen caps each
#     segment at 65,536 whether streaming or not and hands back a continuation
#     token past it. So `maximum_output_tokens` is 65,536 here and 32,768 on the
#     other two, and that difference is real rather than an oversight.
#   * IT HAS FOUR THINKING LEVELS AND DEFAULTS TO HIGH. Argon and Carbon
#     document LOW/MEDIUM/HIGH with MEDIUM as the default and reject `xhigh`;
#     Hydrogen adds XHIGH and defaults to HIGH. A request that omits
#     thinking_level therefore thinks harder, and costs more, on Hydrogen than
#     on either of them, and an effort sweep ported from Argon does not map.
#   * ITS PRICES ARE STANDARD, NOT INTRODUCTORY. Every other dated rate in this
#     file steps up (Argon on December 1, 2026; the 3.x Flash tier on January 1,
#     2027). Hydrogen has no announced step-up, so the audit that finally
#     doubles the dated rates must leave this entry alone. Its $1.50/$7.50 is
#     also exactly what gemini-3.8-flash BECOMES on January 1 and exactly 3.8
#     Flash's batch twin doubled, so these numbers collide with that entry's
#     from two directions at once: see the standing warning above about every
#     price here having a plausible-looking halved twin.
#
# WHAT DID NOT CHANGE: no price moved on any previously catalogued model, and no
# catalogued model's availability, deprecation or retirement status changed.
# Hydrogen is the only Gemini 4 model with a Gemini API free tier; Carbon and
# Argon are both paid-tier only.
#
# STILL DELIBERATELY ABSENT, and the list grew by one with Carbon's GA:
# `gemini-4-carbon-cyber-permissive`, the same core model without the cyber
# guardrails, served to Fairwind defenders only and priced at the
# post-introductory $4/$20 with thinking defaulting to HIGH rather than MEDIUM.
# Same reasoning as `gemini-4-argon-cyber-permissive` and
# `gemini-3.8-flash-cyber` above: it would 404 for every key this catalog
# serves. Adding Carbon does NOT imply adding its permissive twin.
#
# DECEMBER 1 IS STILL THE NEAREST DATE AFFECTING A CATALOGUED ENTRY, now 15 days
# out, and it now affects TWO entries rather than one: Argon AND Carbon both go
# from $2/$10/$0.10 to $4/$20/$0.20 that day. An audit that runs after it must
# double all three hints on BOTH, not just on Argon.
# [DISCHARGED at the November 30, 2026 audit — both entries carry $4/$20/$0.20
# now. Do not act on this paragraph again; see the November 30 block below.] The Flash tier's January 1,
# 2027 step-up is 46 days out and covers gemini-3.8-flash and gemini-3.6-flash
# but NOT gemini-4-hydrogen. November 17 (preview TTS and Live shutdowns, one
# day out) and November 19 (gemini-3.6-flash leaving the Agent Platform only)
# both remain not-ours, for the reasons recorded above.
#
# NOVEMBER 23, 2026 AUDIT — GEMINI 4 NEON, and the Gemini 4 line is now FOUR
# models in six weeks. Released November 18, 2026, generally available with no
# preview period, and it slots BETWEEN Carbon and Hydrogen rather than above or
# below the pair: Google's own model guide describes it as finishing faster with
# fewer output tokens than Carbon while handling harder reasoning than Hydrogen.
# So the tier order in this catalog is now Carbon > Neon > Hydrogen, with Argon
# legacy beside Carbon.
#
# THE ONE THING MOST LIKELY TO BE GOT WRONG ABOUT NEON'S PRICE, because the
# answer flips on a fixed date: $3/$15 is MORE expensive than Carbon through
# November 30, 2026 and CHEAPER than Carbon from December 1, 2026. Carbon is on
# introductory $2/$10 through November 30 and steps up to $4/$20; Neon's $3/$15
# is STANDARD with no step-up announced and no long-context surcharge, flat
# across the full window. An audit that reads "mid tier" as "cheaper than the
# frontier model" is therefore WRONG through November 30, 2026 and RIGHT from
# December 1, 2026 — and a costing comparison written before that date goes
# stale on it without any price moving on Neon at all. Cached input is $0.15, i.e. 0.05x input, the same ratio Carbon,
# Argon and Hydrogen use.
#
# NEON IS DERIVED FROM CARBON BUT DOES NOT INHERIT CARBON'S CONTRACT, and both
# departures follow HYDROGEN instead, which is the opposite of what "adapted
# from Carbon" suggests:
#   * FOUR thinking levels (LOW/MEDIUM/HIGH/XHIGH) defaulting to HIGH, where
#     Carbon documents three defaulting to MEDIUM and 400s on `xhigh`. A sweep
#     ported from Carbon under-uses the scale; one ported to Carbon 400s.
#   * Non-streaming max output 65,536, not Carbon's 32,768.
# Like Carbon and Argon it is PAID-TIER ONLY — Google's pricing page states
# plainly that Neon is not available on the Free tier — so Hydrogen remains the
# only Gemini 4 model with a Gemini API free tier. Context caching is implicit
# only, with a 4,096-token minimum and no explicit cache to pin.
#
# ONE FIGURE HERE IS CONTESTED and the catalog takes the conservative reading:
# MAX OUTPUT. Most write-ups give a default synchronous cap of 65,536, which is
# what this entry carries and what matches Hydrogen; one quotes the Agent
# Platform guide saying the output limit is settable between 32,768 and
# 1,048,576 with 1,048,576 as the default, which would be a different shape
# again from every other model in this file. 65,536 is carried because it is
# the figure the majority of sources report AND the one this catalog's
# convention asks for — the ceiling a single plain non-streaming POST reaches,
# which is the path `GeminiClient.chat()` takes. If the 1,048,576 default is
# real it affects long decode, not that path. Re-check against a first-party
# table when one is reachable.
#
# WHAT DID NOT CHANGE at the November 23, 2026 audit: no price moved on any
# previously catalogued model, no catalogued model gained a deprecation or
# retirement date, and Google has announced nothing against Carbon, Hydrogen,
# Argon or the 3.x entries alongside this release.
#
# NOVEMBER 30, 2026 AUDIT — THE DECEMBER 1 STEP-UP IS NOW APPLIED, and it is
# the only change here. Gemini 4 Carbon and Gemini 4 Argon left introductory
# pricing: both go from $2/$10 with $0.10 cache reads to $4/$20 with $0.20
# cache reads, effective December 1, 2026, and both entries' hints now carry
# the POST-STEP-UP STANDARD TIER. This inverts the direction of the file's
# standing caveat — for five audits the hints were the introductory tier and
# costing *after* the date doubled them; from now on the hints are standard and
# costing traffic dated ON OR BEFORE NOVEMBER 30, 2026 must HALVE them.
#
# The step-up was applied on November 30 rather than December 1 because this
# catalog's audits are not daily and the alternative was shipping a known
# under-price: the rate is correct from December 1 onward and is wrong only for
# traffic billed in the remaining hours of November 30, 2026. A reader
# reconstructing a cost inside that window must use the introductory figures
# recorded in both entries' descriptions, not these hints.
#
# WHEN THESE RATES ACTUALLY GO LIVE IS A DEPLOY QUESTION, NOT A CALENDAR ONE,
# and that is the one thing to understand before merging a change to them.
# `server/build.sh` runs `manage.py load_llm_models` on every deploy, which
# writes these hints into `finance.PricingConfig`, and PricingConfig has NO
# effective-from column — a usage record bills against whatever row is active
# when it is recorded. So these figures take effect WHEN THIS LANDS, not on
# December 1. Landing before then over-bills Carbon and Argon 2x for the rest of
# November 30 (credit_cost also recomputes 4 -> 8); landing after is correct.
# Google publishes the two dates but NO TIMEZONE for the switch — the only
# Pacific Time commitment in its API docs is the daily quota reset, which is a
# quota boundary and not a billing one — so the earliest unambiguously safe
# deploy is after midnight PT on December 1, 2026 (08:00 UTC), not midnight UTC.
#
# THE REAL GUARD AGAINST A SECOND DOUBLING IS NOT THIS PROSE. It is the pinned
# assertions in `tests/models/test_google_models.py`, which require exactly
# (4.0, 20.0) and 0.20 on both entries: a re-applied step-up fails CI. The
# discharge markers scattered through the dated blocks above are a courtesy to
# the reader, not the mechanism — do not rely on them alone.
#
# SYSTEMIC FOLLOW-UP, NOT FIXED HERE AND WORTH TRACKING: this catalog cannot
# express WHEN a rate starts, so every dated step-up can only be applied early
# (over-billing) or late (under-billing), with the timing enforced by nothing
# but when someone merges. The fix is an effective-dated rate on ModelConfig —
# a (effective_from, rates) schedule — honoured by ImportLLMModelsFromProviders
# or by the PricingConfig lookup, so the date rather than the deploy decides.
# The next occasion is the Flash tier on January 1, 2027. Raised on the review
# of this change and deliberately not bundled into a data update.
#
# TWO CONSEQUENCES THAT ARE NOT PRICE FIELDS and are the likeliest thing to be
# got wrong from here:
#   1. NEON IS NOW THE CHEAPER MID TIER. Its $3/$15 never moved, but it was
#      ABOVE Carbon's introductory $2/$10 and is BELOW Carbon's standard
#      $4/$20. Every comparison in the Carbon and Neon entries that read
#      "Neon costs more" was true only through November 30, 2026.
#   2. GEMINI 3.1 PRO IS NOW CHEAPER THAN ARGON on both columns up to 200K
#      prompts ($2/$12 against $4/$20), where Argon's introductory rate used
#      to undercut it on output. That entry's "keep it pinned" rationale
#      gained a real cost argument it did not have before and its description
#      has been corrected accordingly — this was a live mispricing claim in
#      the file, not just stale prose.
#
# WHAT DID NOT MOVE on December 1: Neon and Hydrogen are on standard rates with
# no announced step-up, ever. The Flash tier's step-up (3.8 Flash and 3.6
# Flash, $0.75/$3.75 to $1.50/$7.50) is a SEPARATE, LATER event on January 1,
# 2027 — 32 days out and NOT yet applied, so the next audit to touch this file
# before then must not fold the two together. No catalogued model gained a
# deprecation or retirement date at this audit, no new Gemini model shipped
# between November 23 and November 30, 2026, and the Gemini API deprecations
# page still shows no shutdown date for 3.5 Flash-Lite, 3.8 Flash or 3.6 Flash.
# The one dated event that PASSED in that week is 3.6 Flash's November 19, 2026
# Gemini Enterprise Agent Platform retirement, which never governed the Gemini
# API and so does not remove the entry; see that entry's description.
#
# STILL DELIBERATELY ABSENT: no Neon cyber-permissive variant has surfaced, but
# if one does it gets the same treatment as `gemini-4-carbon-cyber-permissive`
# and `gemini-3.8-flash-cyber` above — Fairwind-gated, so it would 404 for
# every key this catalog serves.
#
# SOURCING IS WORSE THAN EVER AND THESE THREE ENTRIES (Carbon, Neon, Hydrogen)
# ARE THE LEAST FIRST-PARTY-VERIFIED IN THIS FILE. The per-token rates on the older entries
# are still carried on the October 19 first-party confirmation, now four weeks
# stale. For Carbon, Neon and Hydrogen nothing first-party was read at all:
# ai.google.dev, aistudio.google.com, docs.cloud.google.com and openrouter.ai
# all fail to resolve from this environment, and cloud.google.com resolves but
# serves the Vertex pricing path as a contentless shell and 301s both the
# model-list and the model-guide paths to the unreachable
# docs.cloud.google.com. Re-confirmed at the November 23, 2026 audit, where the
# one Google-hosted Neon page that exists
# (`.../gemini-enterprise-agent-platform/models/guides/gemini-4-neon`) could be
# reached only as a search-result quotation. Every figure in the three
# newest entries rests on multiple independent search results quoting Google's own
# pricing page, changelog and Agent Platform model guides, cross-checked for
# agreement: $2/$10 and $1.50/$7.50 were each corroborated by several
# unrelated sources, and the max-output and thinking-level details come from
# search results quoting the Agent Platform developer guides directly. Treat
# them as well-corroborated but UNVERIFIED, and re-read both against a
# first-party table the moment one is reachable. The Anthropic file in this
# package is first-party-verified and this one is not; do not present a
# cross-provider price comparison as equally evidenced on both.
#
# DECEMBER 7, 2026 AUDIT. The sourcing situation is UNCHANGED and the egress
# list above was re-tested on this date, host by host: ai.google.dev,
# aistudio.google.com and blog.google all fail to resolve, and cloud.google.com
# still serves the Vertex generative-AI pricing path as a contentless shell. So
# every Gemini figure in this file remains search-result corroboration of
# Google's own pages rather than a first-party read, for the fifth audit
# running, and the asymmetry with anthropic.py (which WAS read first-party at
# this audit, from platform.claude.com) is wider than ever rather than closing.
#
# TWO THINGS CHANGED HERE AND BOTH WERE PREDICTED IN THIS FILE:
#   1. THE DECEMBER 1, 2026 STEP-UP HAPPENED. Carbon's $4/$20 with $0.20 cache
#      reads — written one day early at the November 30 audit, which is the one
#      judgement call in that audit that could have gone wrong — is now
#      corroborated as the live rate by several independent sources reporting
#      the introductory period as ended. The forward-tense wording in the
#      Carbon, Neon, Hydrogen and 3.8 Flash entries has been moved to past
#      tense; the HINTS DID NOT MOVE, because they were already correct.
#      Writing them a day ahead turned out right, but note what made it safe:
#      the increase was DATED AND PUBLISHED IN ADVANCE WITH BOTH RATES STATED.
#      Contrast gpt-5.6-sol in openai.py, where a promotional FLOOR lapsed with
#      no successor rate published and three audits correctly refused to move
#      the hints on the calendar — do not generalise the Carbon precedent into
#      "act on the date", because that is the opposite lesson.
#   2. GEMINI 4 ARGON IS DEPRECATED AND HAS BEEN REMOVED from GOOGLE_MODELS.
#      Google's December 3, 2026 changelog routes the id to gemini-4-carbon from
#      December 15, 2026 and drops it from AI Studio's picker on the same date.
#      That is the second instance of the deprecated-with-automatic-routing case
#      the October 26, 2026 note set the rule for, and it was handled the same
#      way. See the removal note below for why removal beats a legacy note even
#      though, unlike gemini-3.5-flash, nothing here was mis-priced.
#
# NO OTHER GEMINI PRICE MOVED and NOTHING WAS ADDED. Gemini 4 Neon
# (November 18, 2026) is still the newest model this catalog carries. The one
# Google release in the week to December 7 is GEMINI 4 LIVE and GEMINI 4 LIVE
# TRANSLATE (around December 2-3, 2026), and both are DELIBERATELY ABSENT for
# the reason the 3.8 Live pair below already records: they are Live API
# speech-to-speech models priced on separate audio and text rates in both
# directions, where `ModelConfig` carries one input/output pair, so any entry
# would misprice at least one modality. Neon's description now says "newest
# TEXT model" rather than "newest model" for exactly this reason.
#
# ONE DATE STILL AHEAD, and it is now the only scheduled Gemini price change
# left: 3.8 Flash and 3.6 Flash step from the introductory $0.75/$3.75 with
# $0.075 cache reads to $1.50/$7.50 with $0.15 on JANUARY 1, 2027 — about three
# weeks out, so it is the next thing an audit of this file has to act on. It is
# dated and published with both rates stated, so it is a Carbon-shaped change,
# not a gpt-5.6-sol-shaped one.
#
# DECEMBER 11, 2026 AUDIT. NO PRICE MOVED, NOTHING WAS ADDED AND NOTHING WAS
# REMOVED. Gemini 4 Carbon is still the only Gemini 4 frontier id and still the
# capability ceiling here, Gemini 4 Neon is still the newest TEXT model this
# catalog carries, Hydrogen is still the only Gemini 4 model with a free tier,
# and the deprecated-with-routing pair (gemini-4-argon to Carbon, gemini-2.5
# Pro/Flash to 3.8 Flash and 3.5 Flash-Lite) are unchanged. The negative is
# recorded rather than left implicit because the SAME audit added a new OpenAI
# flagship to openai.py: one provider shipping does not mean all three did, and
# an audit that assumes symmetry invents entries.
#
# FOUR GOOGLE RELEASES LANDED IN THE WEEK TO DECEMBER 11 AND ALL FOUR ARE
# DELIBERATELY ABSENT, each for a reason this file already applies:
#   * GEMINI TRANSCRIBE 1 and GEMINI TRANSCRIBE LIVE 1 (about December 10,
#     2026), speech-to-text, one batch and one real-time streaming across 88
#     languages. Absent for the reason the Gemini 4 Live pair and the 3.8 Live
#     pair already are: audio-in models priced on per-modality rates, where
#     `ModelConfig` carries one input/output pair, so any entry would misprice
#     at least one modality. These are the narrower case of it — speech in,
#     text out — but the mismatch is the same.
#   * GEMINI NANO BANANA 3 (December 8, 2026 changelog), image generation and
#     editing. Absent because this catalog is text-completion models reached
#     through `chat()`; an image model has no input/output token pair to cost
#     and no thinking_level.
#   * THE GEMINI DECISIONS API. A separate endpoint, not a model id for this
#     client — the same reason OpenAI's Decisions API is excluded in openai.py.
# Neon's description keeps the word "TEXT" in "newest TEXT model" for exactly
# this accumulating reason: four of the last six Gemini releases have been
# non-text, and an audit that reads "newest model" literally will keep trying
# to add one of them.
#
# SOURCING, DECEMBER 11, 2026: unchanged, sixth audit running. ai.google.dev
# and aistudio.google.com still fail to resolve, so every Gemini figure here
# remains search-result corroboration of Google's own pages rather than a
# first-party read, while anthropic.py was read first-party again on this date.
# The asymmetry is now three-way and worth stating once: anthropic.py is
# first-party-verified, this file is corroborated against a provider page that
# cannot be opened, and the GPT-6.3 Astra entry added to openai.py on this date
# is corroborated with no aggregator fallback either (openrouter.ai began
# failing to resolve at this audit too). Do not present a cross-provider price
# comparison drawn from all three as equally evidenced.

# DECEMBER 20, 2026 AUDIT. ONE MODEL WAS ADDED AND IT IS THE FIRST GEMINI
# RELEASE SINCE NEON THAT BELONGS IN THIS CATALOG AT ALL: GEMINI HELIUM
# (`gemini-helium`), generally available December 18, 2026 on both the free and
# the paid Gemini API tier, is Google's named SUCCESSOR TO GEMINI 4 HYDROGEN and
# is catalogued below. No price moved on any existing entry and nothing was
# removed.
#
# THE THING MOST LIKELY TO BE GOT WRONG ABOUT IT IS THE NAME, not the price: it
# is "Gemini Helium", with NO GENERATION NUMBER — not "Gemini 4 Helium" — even
# though it succeeds a Gemini 4 model, inherits Gemini 4's cache ratio and sits
# in the Gemini 4 Flash slot. Google dropped the number on this release, so an
# audit that "corrects" the id to `gemini-4-helium` writes a 404. The element
# naming carries on from Hydrogen either way.
#
# PRICE IS UNCHANGED FROM HYDROGEN ON EVERY COLUMN — $1.50/$7.50 with cached
# input at $0.075 — which makes this the rare succession with NO cost argument
# in either direction, and the reason Hydrogen is marked legacy rather than
# repriced. What Google claims instead is roughly 40% FEWER OUTPUT TOKENS for
# the same work, and because output tokens bill at $7.50 either way that is a
# real bill reduction this catalog CANNOT EXPRESS: identical rates, fewer
# tokens. It is the mirror image of the Argon-to-Carbon note below, where the
# routed workload kept its rate and could see its output bill RISE. Both are
# token-COUNT statements, not rate statements, and neither fits a ModelConfig.
#
# HYDROGEN IS KEPT, MARKED LEGACY, AND MUST NOT BE REMOVED on this release.
# This is NOT the deprecated-with-automatic-routing case that took out
# gemini-4-argon, gemini-3.7-flash and gemini-3.5-flash: Google has published
# NO shutdown date for `gemini-4-hydrogen` on the Gemini API, does NOT route it
# anywhere, and Google Cloud still lists it generally available. Several
# secondary write-ups say Helium "retired" Hydrogen; what they are describing is
# the GEMINI APP, where Helium replaced it in the picker. The API id is
# unaffected, and this catalog's callers reach the API. A request naming
# Hydrogen is still answered by Hydrogen at Hydrogen's rates, so the entry's
# contract is still true — the test for the Argon case spells out why a routed
# id is worse to carry than a retired one, and neither condition holds here.
#
# ONE CONSEQUENCE OF KEEPING IT that a later audit should not mistake for an
# oversight: `gemini-4-hydrogen` is the workhorse id at roughly half a dozen
# PRODUCTION call sites in server/ (gap analysis, brand vision, creative copy,
# creative checks, creative tagging, and the GEO_GEMINI_MODEL default). None was
# repointed here, deliberately. Repointing call sites is a migration, not a
# catalog refresh, and with no shutdown date and no price delta there is nothing
# forcing it; the capability and token-count gains argue for it, which is the
# `migrate-llm-models` skill's job and wants its own evaluation.
#
# THREE PARAMETER-CONTRACT NOTES, because this release moves the scale for the
# first time since Hydrogen:
#   1. FIVE THINKING LEVELS. Helium RESTORES `minimal`, which every Gemini 4
#      model rejects with a 400, and keeps Hydrogen's `xhigh` — so its scale is
#      minimal/low/medium/high/xhigh, the widest in this file, with HIGH the
#      default as on Hydrogen and Neon. It is therefore the first model here to
#      take BOTH ends, which is why the test pinning `xhigh` to
#      "Hydrogen and Neon" and `minimal` to the Flash-Lite tier had to be
#      rewritten rather than extended.
#   2. `thinking_budget` IS STILL A 400, as on the whole Gemini 4 line.
#   3. EXPLICIT CONTEXT CACHING IS STILL UNSUPPORTED — implicit only, on
#      prefixes from 4,096 tokens. `cachedContents` must be dropped, exactly as
#      on Hydrogen and Neon.
#
# SAMPLING PARAMETERS: the id goes into `_NO_SAMPLING_PARAMS` with the rest of
# the modern line, but note the evidence here is WEAKER AND CONFLICTING rather
# than the settled "accepted and silently ignored" of Gemini 4. One write-up has
# the legacy sampling fields raising a parameter error on this id; another has
# temperature and top_p ignored as usual but `top_k` returning a 400. The set
# membership is correct under EITHER reading — it makes the client stop sending
# them — and that is the safe direction: dropping a parameter that would have
# been ignored costs nothing, while sending one that 400s fails the request.
# What is NOT safe is reasoning from this entry that Helium behaves like
# Hydrogen here; if a later audit can reach Google's docs, this is the first
# thing to settle.
#
# NOT ADDED, and the list keeps growing for the same reason: nothing else Google
# shipped in the week to December 20 is a text-completion model reached through
# `chat()`. Neon's "newest TEXT model" wording has been handed to Helium, which
# is now the newest text model here; Carbon remains the capability ceiling and
# the only Gemini 4 frontier id.
#
# SOURCING, DECEMBER 20, 2026: WORSE THAN THE LAST SIX AUDITS, and this is the
# first entry in this file added with no provider page and no aggregator either.
# ai.google.dev, aistudio.google.com, docs.cloud.google.com and dev.to all fail
# to resolve from this environment, and cloud.google.com resolves only to
# redirect to the blocked docs host; openrouter.ai and artificialanalysis.ai,
# the fallbacks earlier audits leaned on, fail to resolve too. So every Helium
# figure below is multi-source search-result corroboration ONLY. The rates
# ($1.50/$7.50/$0.075), the 1,048,576 context window and the December 18 date
# agreed across five or more independent same-day write-ups; THE 65,536 OUTPUT
# CAP DID NOT and is the weakest number in the entry — one aggregator lists 1M,
# one says 64K synchronous, and the majority say 65,536, which is also this
# file's convention (the ceiling one plain non-streaming POST reaches) and what
# Hydrogen carries. anthropic.py was read FIRST-PARTY again on this date, so the
# three-way asymmetry the December 11 note describes still holds and is now
# wider: do not present a cross-provider price comparison drawn from all three
# as equally evidenced.

# DECEMBER 21, 2026 AUDIT. NO PRICE MOVED, NOTHING WAS ADDED AND NOTHING WAS
# REMOVED. Gemini Helium (December 18, 2026) is still the newest text model this
# catalog carries, three days on; Gemini 4 Carbon is still the capability
# ceiling and still the only Gemini 4 frontier id; Gemini 4 Neon is still the
# mid tier and Gemini 4 Hydrogen is still kept, still marked legacy and still
# carrying no shutdown date on the Gemini API.
#
# WHAT THIS AUDIT ADDS IS A NAMED ABSENCE, because it is the first Google model
# in months that a later audit could plausibly try to catalogue: GEMINI TITANIUM
# (announced DECEMBER 16, 2026) is a restricted frontier CYBERSECURITY model and
# is DELIBERATELY NOT CATALOGUED. It is gated behind Fairwind Beacon, a new tier
# of Google's Fairwind programme, and eligibility is limited to critical
# infrastructure operators, allied governments and authorized red-team and
# research providers; Google has said it has no current plans to offer it as a
# mainstream Gemini model. So it would 403 for every key this catalog serves —
# exactly the reasoning anthropic.py applies to the Mythos line and this file
# and openai.py apply to their other cyber-tier models, and the reason this is
# an absence rather than an omission.
#   * ITS REPORTED RATES ARE NOT EVIDENCE-GRADE EITHER, which is worth stating
#     so that a later audit with an access grant does not simply lift them:
#     $6/$30 per 1M input/output is what the secondary coverage agrees on, but
#     CNBC reports that Google did not disclose pricing, and Google's developer
#     pricing page retrieved December 18, 2026 does not list Titanium at all.
#     Two sources also compare it ("roughly double Gemini 4 Neon", "under a
#     third of GPT-6 Cyber") rather than quoting a rate card. If access ever
#     arrives, the rates have to be sourced again from scratch.
#   * GOOGLE'S OWN PERFORMANCE FIGURES are also Google's own — the 140
#     previously unknown Chromium vulnerabilities figure is unaudited — so
#     nothing about this model should be repeated here as measured.
#
# THREE FURTHER NON-EVENTS from the week, all absent for the per-modality reason
# the Live pair established: GEMINI DECISION 2 (around December 15, 2026) is
# served through the DECISIONS API, not `generateContent` — it is called as
# `client.decisions.create`, answers typed yes/no, multiple-choice and score
# questions with probabilities, and is priced $0.10 input against $0 OUTPUT,
# which is not a shape this schema can hold and not a model `chat()` can reach;
# GEMINI LIVE 1 and GEMINI LIVE DUPLEX 1 (about December 16, the latter reported
# at $0.09/min audio) are per-minute realtime speech; and LYRIA 4 is music. None
# is a text-completion model.
#
# THE NEAREST API DATE IN ANY OF THE THREE CATALOG FILES IS STILL THIS FILE'S, AND
# IT IS NOW ELEVEN DAYS OUT — "API date" meaning one that moves a rate or removes
# an id, which is the only sense these notes ever use. openai.py carries a NEARER
# PRODUCT-SURFACE date that is not one of those (gpt-5.6-sol leaves ChatGPT on
# December 23, 2026, changing no catalog entry), so an auditor reading this file
# alone should not conclude nothing happens before January. On JANUARY 1, 2027 the
# introductory rates on
# `gemini-3.8-flash` and `gemini-3.6-flash` double from $0.75/$3.75 to
# $1.50/$7.50, with cached input going $0.075 to $0.15. That is a DATED,
# PUBLISHED increase with both rates stated in advance, so the hints move ON the
# date — act on it the way Carbon's December 1 step-up was acted on, and NOT the
# way gpt-5.6-sol's lapsed promotional floor was (a floor lapsing is not a price
# change; a published step-up is). It must NOT be applied to Helium, Hydrogen or
# Neon, whose rates are standard with no introductory period. An audit running
# in the first days of January that forgets this will under-bill both Flash
# entries by half.
#
# ONE DEPRECATION THAT IS NOT OURS: `gemini-2.5-pro` is reported deprecated with
# requests routing to 3.8 Flash and billing at 3.8 Flash rates from December 1,
# 2026. It has never been catalogued here, so there is nothing to remove — and
# note that if that routing is real, traffic arriving on the 2.5 Pro id will
# start billing at the DOUBLED Flash rate on January 1 along with everything
# else routed there.
#
# SOURCING, DECEMBER 21, 2026: unchanged from the December 20 audit and still
# the weakest of the three files. ai.google.dev, aistudio.google.com and
# docs.cloud.google.com all fail to resolve from this environment;
# cloud.google.com resolves but 301s its Vertex docs paths to the blocked host,
# so the rate table earlier audits read is still out of reach; openrouter.ai and
# artificialanalysis.ai are both gone. Every figure in this file remains
# multi-source search-result corroboration, with Helium's 65,536 output cap
# still the weakest number in it. anthropic.py was read first-party again on
# this date, so the three-way asymmetry holds.

# DECEMBER 28, 2026 AUDIT. NO PRICE MOVED, NOTHING WAS ADDED AND NOTHING WAS
# REMOVED, BUT ONE DESCRIPTION WAS CORRECTED AND IT WAS A DANGLING SUCCESSOR
# POINTER — the kind of drift that survives precisely because the numbers
# around it stay right. gemini-3.1-pro told its reader that "new work belongs
# on Argon" and named Gemini 4 Argon as its successor. Google DEPRECATED that
# id on December 3, 2026 and has ROUTED IT TO GEMINI 4 CARBON SINCE DECEMBER
# 15, 2026 — facts this very file already recorded in `_ROUTED_MODEL_IDS` and
# in the Helium and Hydrogen entries, which is what makes the miss instructive:
# the file knew, and this entry did not. So since December 3 the Pro entry has
# been pointing migrations at an id that no longer resolves to a model of its
# own, and the three audits since then each read past it. The entry now names
# Carbon.
#
# TWO THINGS THE FIX DELIBERATELY DID NOT CHANGE, because an audit re-reading
# it will be tempted to. First, the PRICE COMPARISON is untouched and still
# correct, since Argon routed at Carbon's rates and the two shared a rate card:
# Carbon is $4/$20 against this model's $2/$12 UP TO 200K. READ THAT AS TIERED,
# NOT FLAT — above 200K this model steps to $4/$18, so Carbon's input is EQUAL
# there rather than dearer and only its output stays above. "Carbon is dearer on
# both columns" holds only below 200K; the entry's own prose says so, and this
# note must not be quoted as the flat version in a >200K cost estimate. Second,
# the DATE of that reversal stays DECEMBER 1, 2026, when the frontier tier's
# introductory $2/$10 ended — it is NOT December 15 and must not be re-dated to
# the routing date.
#
# ONE MIGRATION GOTCHA WAS RE-POINTED AND TWO ARE NEW, and the distinction
# matters because a later audit must not read the new two as already-evidenced.
# The old text carried exactly one — `thinking_budget` 400s rather than being
# ignored — which Carbon inherited from Argon and which was simply re-pointed.
# The two added here were derived from THIS FILE'S OWN CONFIG this run, not from
# a provider page: max output DROPS from 65,536 to 32,768 on a plain
# non-streaming Carbon request, and the THINKING DEFAULT drops from `high` to
# `medium`. NOTE WHAT THE FIX DELIBERATELY DOES NOT CLAIM, because an earlier
# draft of this note got it backwards: `_THINKING_LEVELS_BY_MODEL` gives 3.1 Pro
# and Carbon the SAME LOW/MEDIUM/HIGH scale and both 400 on `minimal` and
# `xhigh`, so an effort sweep PORTS UNCHANGED between them and only the
# omitted-level default moves. The draft asserted the scale did not port; it
# does, and the real cost signal is that a request omitting the level thinks
# less — and bills fewer output tokens — once repointed at Carbon.
#
# THE DESCRIPTION DELIBERATELY CARRIES NONE OF THE ABOVE, and that is this
# file's own rule rather than a style preference: the note at the top of this
# file (see the Argon leaderboard paragraph) says a `description` renders in the
# model picker, where "a user choosing a model needs to know which one to pick,
# not how this catalog reasons about an id". A first draft of the rewrite broke
# that rule and Devin's review caught it — it named `_ROUTED_MODEL_IDS` twice,
# said "the successor this entry used to name", and instructed a future audit
# not to re-date the reversal, growing the rendered tooltip from 1,429 to 2,587
# characters. Those four facts live HERE now and the description is back to
# user-facing copy at 1,850 characters. So, recorded for the next audit rather
# than for a user: `gemini-4-argon` is absent from GOOGLE_MODELS but present in
# `_ROUTED_MODEL_IDS` and `_NO_SAMPLING_PARAMS`, the id is STILL CALLABLE and is
# answered by Carbon at Carbon's rates (it simply names no distinct model), and
# the December 1 reversal date must not be re-dated to the December 15 routing
# date.
#
# ONE COST CLAIM WAS WRONG IN BOTH DRAFTS AND IS NOW FIXED, found by the same
# review: "it is the cheaper model at every prompt size" does not survive a
# cache-heavy prompt. Above 200K this entry's cache reads are $0.40 against
# Carbon's $0.20 while the two INPUT rates are equal at $4, so Carbon can be
# cheaper there — 900K cached plus 100K fresh input with 10K output is $0.94
# here against $0.78 on Carbon, and only output ($18 against $20) still favours
# this entry. The description now states the crossover instead of a blanket
# "cheaper". AN AUDIT COMPARING ANY TWO ENTRIES IN THIS FILE SHOULD CHECK ALL
# THREE RATES, not just input and output: this is the second time a Gemini
# comparison here has been written from the headline pair alone.
#
# NO NEW GEMINI MODEL IN THE WINDOW. Gemini Helium (December 18, 2026) is still
# Google's newest text model and was already catalogued at the December 20
# audit; nothing shipped December 22-28. Two December releases that are NOT
# ours and should not be mistaken for missed models at a later audit: Gemini 4
# Live (December 2) and Gemini Live 1 (December 16) are both Live API ids, the
# realtime/voice surface, not the generateContent text catalogue this file
# serves — and the Helium entry already records that bidirectional voice is
# unsupported on `gemini-helium`, which is the same boundary seen from the
# other side.
#
# THE JANUARY 1, 2027 FLASH STEP-UP IS NOW FOUR DAYS OUT AND THIS AUDIT
# CORRECTLY DID NOT APPLY IT. gemini-3.8-flash and gemini-3.6-flash both double
# from $0.75/$3.75 with $0.075 cache reads to $1.50/$7.50 with $0.15 on that
# date; the hints below still carry the introductory rates, which is right for
# every request billed through December 31, 2026. THIS IS THE LAST AUDIT THAT
# MAY LEAVE THEM ALONE. The next audit to run on or after January 1 MUST raise
# all six figures, and an audit that runs after the date and changes nothing
# there leaves every affected request billing at HALF its real cost. Act on it
# the way the Carbon step-up was acted on, not the way gpt-5.6-sol's lapsed
# promotional floor was: this is a DATED, PUBLISHED increase with both rates
# stated in advance, so the hints move on the date. The step-up must NOT touch
# gemini-helium, gemini-4-hydrogen or gemini-4-neon, whose $1.50/$7.50 is a
# STANDARD rate that merely collides with the number 3.8 Flash arrives at.
#
# SOURCING, DECEMBER 28, 2026: unchanged and still the weakest of the three
# files. ai.google.dev, aistudio.google.com and docs.cloud.google.com all fail
# DNS resolution from this environment, re-confirmed this run; cloud.google.com
# resolves but 301s its docs paths to the blocked host, so the Vertex rate table
# is still out of reach, and both aggregator fallbacks (openrouter.ai,
# artificialanalysis.ai) remain gone. NO FIGURE IN THIS FILE WAS READ OFF A
# GOOGLE PAGE THIS RUN; every number is multi-source search corroboration, with
# Helium's 65,536 output cap still the weakest of them. anthropic.py was read
# first-party again on this date, so the three-way asymmetry holds.

GOOGLE_MODELS: Dict[str, ModelConfig] = {
    "gemini-helium": ModelConfig(
        model_identifier="models/gemini-helium",
        name="gemini-helium",
        description="Google's NEWEST TEXT MODEL (generally available December 18, 2026) and the named successor to Gemini 4 Hydrogen, which it replaces as the right default here for latency- and cost-sensitive volume. NOTE THE NAME HAS NO GENERATION NUMBER: it is `gemini-helium`, not `gemini-4-helium`, even though it succeeds a Gemini 4 model, inherits Gemini 4's 5% cache ratio and sits in the Gemini 4 Flash slot — Google dropped the number on this release, so the numbered spelling is a 404. IT IS NOT THE CAPABILITY CEILING: Gemini 4 Carbon still is, and is the only Gemini 4 frontier id (Argon was deprecated on December 3, 2026 and routes to Carbon from December 15). Gemini 4 Neon remains the mid tier between the two. THE PRICE IS HYDROGEN'S, UNCHANGED ON EVERY COLUMN: $1.50/$7.50 per 1M input/output tokens (output includes thinking tokens) with cached input at $0.075, so a costing model built on the Hydrogen entry carries over with no edits and there is NO COST ARGUMENT IN EITHER DIRECTION for the migration. What Google claims instead is roughly 40% FEWER OUTPUT TOKENS for the same work; output bills at $7.50 either way, so that is a real bill reduction this schema cannot express — identical rates, fewer tokens. Costing a Helium workload off this entry's hints is therefore correct per token and may OVERSTATE the bill against the Hydrogen workload it replaced, which is the opposite direction to the Argon-to-Carbon case where the rate held and the token count rose. These rates are STANDARD: no introductory period and no announced step-up, so the January 1, 2027 Flash step-up — the only scheduled Gemini price change still ahead — must NOT be applied to this entry, exactly as it must not be applied to Hydrogen or Neon. LIKE HYDROGEN AND UNLIKE CARBON AND NEON IT HAS A RATE-LIMITED FREE TIER on the Gemini API, so the \"only Gemini 4 model with a free tier\" line Hydrogen carried is no longer unique to it — though strictly Helium is not a Gemini 4 model. 1M token context window (1,048,576) shared by input, thinking AND output. Max output is 65,536 on a plain non-streaming request, as on Hydrogen and Neon rather than Carbon's 32,768 — THIS IS THE WEAKEST FIGURE IN THE ENTRY: sources disagree, one aggregator lists 1M and one a 64K synchronous ceiling, and 65,536 is carried because it is the majority figure, this file's convention (the ceiling one plain non-streaming POST reaches, which is the path this client's `chat()` takes) and Hydrogen's number. FIVE THINKING LEVELS, THE WIDEST SCALE IN THIS FILE, and the one genuine parameter change: thinking_level takes MINIMAL/LOW/MEDIUM/HIGH/XHIGH with HIGH the default. It RESTORES `minimal`, which every Gemini 4 model rejects with a 400, while keeping Hydrogen's `xhigh` — so it is the first model here to take both ends of the scale, an effort sweep ported from Hydrogen under-uses its floor, and one ported from Carbon fails at both ends. `thinking_budget` is still a hard 400, as across Gemini 4. Sampling parameters must not be sent; the reports CONFLICT on whether they are ignored as on Gemini 4 or raise a parameter error here, which is recorded in `_NO_SAMPLING_PARAMS` above rather than asserted either way. Structured outputs, function calling and multimodal (text, image, video, audio, PDF) input are supported; CONTEXT CACHING IS IMPLICIT ONLY, on prefixes from 4,096 tokens, so `cachedContents` must be dropped exactly as on Hydrogen and Neon. TWO LAUNCH GAPS worth knowing before repointing anything: bidirectional voice through the Gemini Live API is NOT supported on this id at launch, and it reportedly has NO EU API ENDPOINT where Hydrogen does — a workload under EU data residency cannot follow the migration yet. EVIDENCE STANDARD, WEAKER THAN ANY OTHER ENTRY IN THIS FILE: no openable provider page and no aggregator either (ai.google.dev, docs.cloud.google.com, openrouter.ai and artificialanalysis.ai all fail to resolve from this environment), so every figure here is multi-source search corroboration. The rates, the context window and the December 18 date agreed across five or more independent same-day write-ups; the output cap did not. See the December 20, 2026 audit note above.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        # 65,536 on a plain non-streaming POST, following Hydrogen and Neon
        # rather than Carbon's 32,768. CONTESTED — see the entry description and
        # the December 20, 2026 audit note; this is the weakest figure here.
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        # Hydrogen's rates exactly, and STANDARD: no introductory period and no
        # announced step-up, so the January 1, 2027 Flash step-up must not touch
        # this entry any more than it touches Hydrogen or Neon.
        input_cost_hint=1.50,
        output_cost_hint=7.50,
        cache_read_cost_hint=0.075,  # 0.05x input — the Gemini 4 ratio, kept
        cache_write_cost_hint=1.875,  # 1.25x input, from January 12, 2027
    ),
    "gemini-4-carbon": ModelConfig(
        model_identifier="models/gemini-4-carbon",
        name="gemini-4-carbon",
        description="Google's frontier model and the strongest thing in this catalog (announced October 28, 2026, generally available on the paid Gemini API November 10, 2026), built for coding and cybersecurity. It is THE ONLY GEMINI 4 FRONTIER ID LEFT: Google deprecated Gemini 4 Argon in its December 3, 2026 changelog and routes that id here from December 15, 2026, so this entry is now both the model to pick for hard reasoning, long-horizon agentic work and coding AND the destination of anything still pinned to Argon. Use Gemini 4 Neon for work that wants most of this model's reasoning with fewer output tokens, and GEMINI HELIUM — not Hydrogen, which Helium superseded on December 18, 2026 — for latency- and cost-sensitive volume. It is no longer Google's newest model — Hydrogen shipped November 12, Neon, which is derived from this model, on November 18, and Gemini Helium, which succeeds Hydrogen, on December 18, 2026 — but it is still the strongest thing in this catalog. THE DECEMBER 1, 2026 STEP-UP HAS NOW HAPPENED and the price order has inverted as predicted: this model's $4/$20 standard rate is ABOVE Neon's $3/$15, so the frontier model is the expensive one again and Neon is the cheaper mid tier. That inversion is live, not pending — audits before December 1 described it in the future tense and that wording is now wrong. FOUR AUDITS CARRIED IT AS UNCALLABLE — launch access was Google's Fairwind programme and US government pre-release testers only — and that gate has now opened exactly as the Argon precedent predicted. It is PAID-TIER ONLY: there is no Gemini API free tier for it, unlike Hydrogen. PRICING IS THE STANDARD TIER AND HAS BEEN SINCE DECEMBER 1, 2026: $4/$20 per 1M input/output tokens with cached input at $0.20. The introductory $2/$10 with $0.10 cached input ran through November 30, 2026 only, so RECONSTRUCTING A COST FOR TRAFFIC DATED ON OR BEFORE NOVEMBER 30, 2026 MUST HALVE THESE HINTS rather than use them as-is — the five audits that carried the introductory figures, plus one that wrote the new ones a day early, are why that caveat is spelled out rather than assumed. Google published the date but NO TIMEZONE for the switch; the only Pacific Time commitment in its API docs is the daily quota reset, so traffic in the hours either side of the boundary is the one window where neither rate can be asserted confidently, and midnight PT (08:00 UTC) is the later of the two readings. ONE BEHAVIOURAL NOTE FOR ARGON MIGRATIONS, from Google's own changelog: this model \"can spend more thinking tokens on complex tasks\" than Argon did. Thinking tokens bill as output, so an Argon workload arriving here on December 15 keeps its per-token rate and can still see its output bill and latency rise — the ids are price-identical, so that rise shows up as token COUNT, not as rate. 1M token context window shared by input, thinking AND output. Max output follows the three-number shape Argon had, and this catalog carries the smallest for the same reason: 32,768 on a non-streaming direct-HTTP request, 65,536 when streaming, and 1,048,576 only through long decode, where max_output_tokens is set above the cap and `continuation_token` is followed across requests. This client's non-streaming path is a direct HTTP POST, so 32,768 is the ceiling a plain call here reaches. Thinking depth is thinking_level (LOW/MEDIUM/HIGH, default MEDIUM); `minimal`, `xhigh` and `max` all 400, and thinking_budget is a hard 400 rather than ignored, as it was on Argon. Sampling parameters are accepted and silently ignored. Structured outputs, function calling and multimodal (text, image, video, audio, PDF) input are supported; context caching is implicit only. A `gemini-4-carbon-cyber-permissive` variant exists at the same standard $4/$20 — it was always priced at the post-introductory rate, so the December 1 step-up closed the gap between the two rather than moving it, and the two are now identically priced — with thinking defaulting to HIGH, but it is Fairwind-gated and is deliberately not catalogued here.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        # The NON-STREAMING per-request ceiling, the path GeminiClient's
        # `chat()` takes. Same three-number shape Argon had; see the note
        # above GOOGLE_MODELS.
        maximum_output_tokens=32768,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        # STANDARD tier, in force since December 1, 2026 and CONFIRMED LIVE at
        # the December 7, 2026 audit (the previous audit wrote these one day
        # ahead of the date; the date has now passed and multiple sources report
        # the step-up as taken effect). The introductory $2/$10 with $0.10 cache
        # reads ran through November 30, 2026 only; costing traffic dated on or
        # before that date must halve these.
        input_cost_hint=4.0,
        output_cost_hint=20.0,
        cache_read_cost_hint=0.20,  # 0.05x input; $0.10 through November 30, 2026
        cache_write_cost_hint=5.0,  # 1.25x input, from January 12, 2027
    ),
    "gemini-4-neon": ModelConfig(
        model_identifier="models/gemini-4-neon",
        name="gemini-4-neon",
        description="The Gemini 4 MID TIER (released November 18, 2026, generally available with no preview period). IT IS NO LONGER THE NEWEST MODEL THIS CATALOG CARRIES — Gemini Helium shipped December 18, 2026 and is catalogued above — and three audits described this entry as \"Google's newest TEXT model\", so that wording is now wrong and has moved to Helium. The qualifier \"text\" stays load-bearing on whichever entry holds it, for the reason the December 7, 2026 audit set out: Gemini 4 Live and Gemini 4 Live Translate (around December 2-3, 2026), the Transcribe pair (about December 10) and Nano Banana 3 (December 8) are all newer than this entry and all deliberately absent, being Live API speech, speech-to-text and image models whose per-modality rates a single input/output pair cannot express. It sits between Carbon and Hydrogen, not above or below the pair — Google describes it as finishing faster with fewer output tokens than Carbon while handling harder reasoning than Hydrogen. Derived from Gemini 4 Carbon. It is NOT the capability ceiling: Carbon still is, and hard long-horizon work belongs there. THE PRICE COMPARISON AGAINST CARBON FLIPPED ON DECEMBER 1, 2026 AND THE FLIP HAS NOW HAPPENED, which is the single thing most likely to be got wrong here: $3/$15 per 1M input/output tokens (output includes thinking tokens) with cached input at $0.15 was MORE expensive than Carbon's introductory $2/$10 through November 30, 2026, and is CHEAPER than the $4/$20 standard rate Carbon stepped up to on December 1 — so \"the mid tier is cheaper than the frontier model\" was FALSE through November 30, 2026 and is TRUE now, WITHOUT ANY PRICE EVER MOVING ON THIS ENTRY. Carbon moved; this did not. Costing historical traffic therefore needs the date: before December 1 this entry was the pricier of the two, after it the cheaper. These rates are STANDARD: no introductory period, no announced step-up, and NO long-context surcharge — flat across the full window, so unlike the OpenAI catalog there is no threshold to re-cost past. Cached input is 0.05x input, the same ratio as Carbon and Hydrogen. PAID TIER ONLY: Google's pricing page states plainly that Neon is not available on the Free tier, so Hydrogen remains the only Gemini 4 model with one. 1M token context window (1,048,576) shared by input, thinking AND output. TWO DEPARTURES FROM THE CARBON IT IS DERIVED FROM, and both follow HYDROGEN instead, which is the opposite of what the lineage suggests. First, thinking depth is thinking_level with FOUR levels — LOW/MEDIUM/HIGH/XHIGH, default HIGH — where Carbon documents three defaulting to MEDIUM and 400s on `xhigh`; so an effort sweep ported from Carbon under-uses this scale, one ported to Carbon fails, and a request that omits the level thinks harder here than the same request on Carbon. THAT IS A TOKEN-COUNT STATEMENT, NOT A DOLLAR ONE, and the two part company on December 1, 2026: from that date a default-effort request emits more billable output tokens here than on Carbon, but each one is cheaper ($15 per 1M against Carbon's $20), so which request costs more money depends on how much the extra thinking adds. Through November 30 the two point the same way and the distinction does not matter. `minimal` is a 400. Second, max output is 65,536 on a plain non-streaming request rather than Carbon's 32,768 — THIS FIGURE IS CONTESTED: most sources give 65,536 as the default synchronous cap and one quotes Google's Agent Platform guide saying the limit is settable between 32,768 and 1,048,576 with 1,048,576 the default. 65,536 is carried because it is both the majority figure and this catalog's convention (the ceiling one plain non-streaming POST reaches, which is the path this client's `chat()` takes); if the 1,048,576 default is real it governs long decode, not that path. Sampling parameters are accepted and silently ignored. Structured outputs, function calling and multimodal (text, image, video, audio, PDF) input are supported; context caching is implicit only, with a 4,096-token minimum and no explicit cache to pin. ARGON HAS SINCE BEEN DEPRECATED, though not by this release: Google's December 3, 2026 changelog routes `gemini-4-argon` to Gemini 4 Carbon from December 15, 2026, and its deprecations page names THIS MODEL as the alternative migration target for callers who want the faster of the two. Carbon and Hydrogen carry no deprecation. Google has also named it \"faster\" than Carbon on that page, which is the first first-party wording to that effect rather than an inference from the output-token claim.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        # 65,536, following Hydrogen rather than the Carbon this model is
        # derived from, whose non-streaming ceiling is 32,768. See the
        # contested-figure note in this entry's description and in the
        # November 23, 2026 audit note above GOOGLE_MODELS.
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        input_cost_hint=3.0,
        output_cost_hint=15.0,
        # 0.05x input. STANDARD rate: no step-up ever, unlike Carbon (which
        # doubled on December 1, 2026, now past) and the 3.x Flash tier
        # (January 1, 2027, the only such date still ahead), so the audit that
        # doubles that dated rate must leave this entry alone — the audit that
        # applied Carbon's step-up did, and so did the one that confirmed it.
        cache_read_cost_hint=0.15,
        cache_write_cost_hint=3.75,  # 1.25x input, from January 12, 2027
    ),
    "gemini-4-hydrogen": ModelConfig(
        model_identifier="models/gemini-4-hydrogen",
        name="gemini-4-hydrogen",
        description="Legacy — succeeded by GEMINI HELIUM (December 18, 2026), which Google names as its successor and which is catalogued above. THE MIGRATION IS FREE ON PRICE AND NOT FORCED: Helium costs exactly what this entry costs on every column ($1.50/$7.50 with $0.075 cached input), so there is no cost argument either way, and Google has published NO SHUTDOWN DATE for this id on the Gemini API, does not route it anywhere, and Google Cloud still lists it generally available — so nothing expires and a request naming this id is still answered by this model at these rates. DO NOT READ \"Helium replaced Hydrogen\" AS GROUNDS TO REMOVE THIS ENTRY: several write-ups say Helium \"retired\" it, but what they describe is the GEMINI APP picker, not the API this entry documents, and this is therefore NOT the deprecated-with-automatic-routing case that took out gemini-4-argon, gemini-3.7-flash and gemini-3.5-flash. The argument for moving is token count, not rate: Google claims roughly 40% fewer output tokens for the same work, which at an identical $7.50 per 1M is a real bill reduction neither entry can express. Helium also restores the `minimal` thinking level this model 400s on, so an effort sweep gains a floor. TWO REASONS A WORKLOAD MIGHT HAVE TO STAY HERE, both launch gaps on Helium rather than strengths of this model: bidirectional voice over the Gemini Live API is unsupported on `gemini-helium` at launch, and Helium reportedly has no EU API endpoint where this model does, so an EU-data-residency workload cannot follow yet. Released November 12, 2026 as the Gemini 4 Flash tier, replacing Gemini 3.8 Flash, which Google names it the upgrade path from. It is NOT the capability ceiling: Carbon is, and Neon is the mid tier between the two of them. Argon no longer sits beside Carbon at all: Google deprecated it on December 3, 2026 and routes it to Carbon from December 15, so the Gemini 4 line this entry belongs to is now three models, not four. It has a rate-limited FREE TIER on the Gemini API where Carbon and Neon are paid-tier only — a property it NO LONGER HOLDS UNIQUELY, since Helium launched on the free tier too, though Helium is strictly not a Gemini 4 model. $1.50/$7.50 per 1M input/output tokens (output includes thinking tokens) with cached input at $0.075. TWO PRICING TRAPS, both the kind this file has been caught by before. First, those rates are STANDARD, not introductory: Hydrogen has no announced step-up, unlike Carbon (which doubled on December 1, 2026, now past) and the 3.x Flash tier (January 1, 2027, now the only such date still ahead) — so an audit that doubles dated rates must not touch this entry, and neither the audit that applied Carbon's step-up nor the one that confirmed it did. Second, $1.50/$7.50 is exactly what 3.8 Flash's introductory $0.75/$3.75 BECOMES on January 1, 2027, and also exactly 3.8 Flash's batch-rate twin doubled, so the two tiers' numbers collide from several directions; Hydrogen costs 2x today's 3.8 Flash and the same as 3.8 Flash from January. 1M token context window (1,048,576) shared by input, thinking and output. MAX OUTPUT DIFFERS FROM CARBON AND IS HIGHER: a single segment stops at 65,536 output tokens whether streaming or not — there is no 32,768 non-streaming cap here — and beyond that Google returns a CONTINUATION finish reason with a continuation token, which long decode follows to reach 1,048,576 minus input; a max_output_tokens above 1,048,576 is a 400. So 65,536 is the ceiling a plain non-streaming call here reaches, twice what Carbon allows. Thinking depth is thinking_level with FOUR levels — LOW/MEDIUM/HIGH/XHIGH, default HIGH — which is a double departure from Carbon: it defaults to MEDIUM and rejects `xhigh`, so an effort sweep carried over from it does not map, and a request that omits thinking_level thinks harder and costs more here than the same request on Carbon. `minimal` is a 400. Sampling parameters are accepted and silently ignored. Structured outputs, function calling and multimodal (text, image, video, audio, PDF) input are supported; context caching is implicit only, with no explicit cache to pin.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        # 65,536 on BOTH paths here, unlike Carbon, whose non-streaming
        # ceiling is 32,768. Google caps each generation segment
        # at 65,536 and hands back a continuation token past it, so this is the
        # most a single non-streaming POST returns.
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        input_cost_hint=1.50,
        output_cost_hint=7.50,
        cache_read_cost_hint=0.075,  # 0.05x input; standard rate, no step-up ever
        cache_write_cost_hint=1.875,  # 1.25x input, from January 12, 2027
    ),
    "gemini-3.8-flash": ModelConfig(
        model_identifier="models/gemini-3.8-flash",
        name="gemini-3.8-flash",
        description="Legacy — superseded by Gemini 4 Hydrogen (November 12, 2026), which Google names the upgrade path from this model and which is catalogued above. The migration is NOT free and NOT urgent: Hydrogen costs $1.50/$7.50 against this model's introductory $0.75/$3.75, twice as much today — but the gap closes to nothing on January 1, 2027, when this entry's introductory rate doubles to exactly Hydrogen's $1.50/$7.50. So keep this for cost-sensitive volume through the end of 2026 and re-evaluate at the step-up, by which point Hydrogen is the same price and the stronger model. Google has published NO shutdown date for this id on the Gemini API, so no deadline is attached. It is also not the most capable model in this catalog, nor the default for hard work: Gemini 4 Carbon is catalogued above and is now the only Gemini 4 frontier id (Argon was deprecated on December 3, 2026 and routes to Carbon from December 15). Improves on Gemini 3.7 Flash for reasoning, coding, and agentic workflows, with native grounding, computer use, and multimodal (text, image, video, audio, PDF) input. It is also what a `gemini-3.7-flash` request now gets: Google deprecated that id on October 8, 2026 and routes it here at identical pricing, which is why 3.7 Flash is no longer carried as its own entry. 1M token context window, 64K max output. Thinking depth is controlled with thinking_level (LOW/MEDIUM/HIGH, default MEDIUM); temperature, top_p, top_k, candidate_count and the frequency/presence penalties are accepted and silently ignored. Introductory pricing of $0.75/$3.75 per 1M input/output tokens (output includes thinking tokens) applies through December 31, 2026, rising to $1.50/$7.50 on January 1, 2027 — re-confirmed at the December 7, 2026 audit and now the ONLY SCHEDULED GEMINI PRICE CHANGE STILL AHEAD, roughly three weeks out, so it is the next thing this file has to act on. Cached input doubles with it, $0.075 to $0.15. Act on it the way the Carbon step-up was acted on and not the way gpt-5.6-sol's lapsed floor was: this is a DATED, PUBLISHED increase with both rates stated in advance, so the hints move on the date, unlike a promotional floor expiring with no successor rate named.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        input_cost_hint=0.75,
        output_cost_hint=3.75,
        cache_read_cost_hint=0.075,  # 0.1x input; $0.15 from January 1, 2027
    ),
    "gemini-3.6-flash": ModelConfig(
        model_identifier="models/gemini-3.6-flash",
        name="gemini-3.6-flash",
        description="Legacy — succeeded by Gemini 3.8 Flash, which is stronger at identical pricing, so new work belongs there. (Gemini 3.7 Flash sat between them and is gone: Google deprecated it on October 8, 2026 and now routes its id to 3.8 Flash.) Kept for two reasons: pinned workloads, and because THIS MODEL IS WHAT A `gemini-3.5-flash` REQUEST NOW GETS — Google deprecated that id on the same date and silently routes it here. Such a request is charged at this entry's $0.75/$3.75, not at 3.5 Flash's $1.50/$9.00, because Google prices what it actually served. Strong coding and agentic performance at Flash-tier pricing, with native grounding and multimodal (text, image, video, audio, PDF) input. 1M token context window; the first generation in which temperature/top_p/top_k are ignored in favour of thinking_level. Introductory pricing of $0.75/$3.75 per 1M input/output tokens applies through December 31, 2026, rising to $1.50/$7.50 on January 1, 2027. ONE RETIREMENT DATE EXISTS FOR THIS MODEL AND IT IS NOT THE GEMINI API'S, AND IT HAS NOW PASSED: Google retired it from the Gemini Enterprise Agent Platform on November 19, 2026, naming Gemini 3.8 Flash as the replacement, while the Gemini API deprecations page — the API this entry describes — still lists it with no shutdown date announced, re-read at the November 30, 2026 audit. A workload reached through the Agent Platform or Vertex should already have migrated; one reached through the Gemini API, as this catalog's callers are, is unaffected and this entry stays. DO NOT READ THE PASSED AGENT PLATFORM DATE AS GROUNDS TO REMOVE THE ENTRY — it governs a different surface, exactly as the entry said before the date arrived.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        input_cost_hint=0.75,
        output_cost_hint=3.75,
        cache_read_cost_hint=0.075,  # 0.1x input; $0.15 from January 1, 2027
    ),
    "gemini-3.5-flash-lite": ModelConfig(
        model_identifier="models/gemini-3.5-flash-lite",
        name="gemini-3.5-flash-lite",
        description="Google's current-generation Flash-Lite model (released July 21, 2026). The fastest and cheapest model in the Gemini 3.5 line (~490 output tokens/sec), built for high-volume, low-reasoning workloads such as search, document processing, and translation. Defaults to minimal thinking; temperature/top_p/top_k are ignored. 1M token context window.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=False,
        input_cost_hint=0.30,
        output_cost_hint=2.50,
        cache_read_cost_hint=0.03,  # 0.1x input
    ),
    "gemini-3.1-pro": ModelConfig(
        model_identifier="models/gemini-3.1-pro",
        name="gemini-3.1-pro",
        description="Legacy — succeeded by Gemini 4 Carbon, which is the stronger model and where new work belongs. Three reasons to pick this one anyway: it is the ONLY 2M-CONTEXT option here, twice Carbon's 1M window; it still HONOURS temperature/top_p/top_k, which Carbon accepts and silently ignores; and on an ordinary prompt it is cheaper. Tiered pricing: $2/$12 per 1M input/output tokens for prompts up to 200K tokens, rising to $4/$18 above 200K, with cache reads $0.20 below the line and $0.40 above it. COST AGAINST CARBON IS NOT ONE-WAY, so cost it on the prompt shape rather than the headline: Carbon's flat $4/$20 is above this model on both columns up to 200K, but above 200K the two input rates are EQUAL ($4) and Carbon's cache reads are HALF this model's ($0.20 against $0.40), so a CACHE-HEAVY prompt over 200K can cost MORE here than on Carbon — 900K cached plus 100K fresh input with 10K output is $0.94 here against $0.78 there. Only output ($18 against $20) still favours this entry at that size. There is no 3.5 Pro between them — it slipped repeatedly and was never released. GA since May 2026, and Google has published NO shutdown date for this id on the Gemini API, so nothing here expires. MIGRATING TO CARBON IS NOT A MODEL-ID SWAP and three things change: `thinking_budget` is a hard 400 across Gemini 4 rather than ignored, so drop it before switching; the thinking scale is IDENTICAL (both LOW/MEDIUM/HIGH, both 400 on `minimal` and `xhigh`) so an effort sweep ports unchanged, but the default moves from `high` here to `medium` on Carbon, so a request that OMITS the level thinks less and bills fewer output tokens after the switch — set it explicitly to hold the old behaviour; and max output DROPS from 65,536 here to 32,768 on a plain non-streaming Carbon request, which is the path this client's `chat()` takes.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=2097152,
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=True,
        input_cost_hint=2.0,
        output_cost_hint=12.0,
        cache_read_cost_hint=0.20,  # 0.1x input below 200K; $0.40 above it
    ),
    "gemini-3.1-flash-lite": ModelConfig(
        model_identifier="models/gemini-3.1-flash-lite",
        name="gemini-3.1-flash-lite",
        description="Legacy — succeeded by Gemini 3.5 Flash-Lite (July 2026) for current-generation quality, but remains available at the lowest price point ($0.25/$1.50 per 1M tokens). Optimized for high-throughput, low-latency, cost-sensitive applications. GA as of May 2026. The only model here with an announced end date: Google's deprecations page lists a shutdown of May 7, 2027, with gemini-3.5-flash-lite as the recommended replacement. (The separate gemini-3.1-flash-lite-preview endpoint was shut down May 25, 2026 and is not this model.)",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=False,
        reasoning=True,
        maximum_context_tokens=1048576,
        maximum_output_tokens=65536,
        token_param_name="max_output_tokens",
        supports_temperature=True,
        input_cost_hint=0.25,
        output_cost_hint=1.50,
        cache_read_cost_hint=0.025,  # 0.1x input (text/image/video; audio $0.05)
    ),
}


GOOGLE_PARAMETERS: list[ParameterConfig] = [
    ParameterConfig(
        field_name="temperature",
        display_name="Temperature",
        description="What sampling temperature to use, between 0 and 2. Higher values like 0.8 will make the output more random, while lower values like 0.2 will make it more focused and deterministic. Deprecated and ignored from Gemini 3.6 Flash / 3.5 Flash-Lite onward.",
        parameter_type=ParameterType.NUMBER,
        default_value=0.5,
        min_value=0,
        max_value=2,
        step=0.1,
        unsupported_models=sorted(_NO_SAMPLING_PARAMS),
    ),
    ParameterConfig(
        field_name="top_p",
        display_name="Top P",
        description="The cumulative probability cutoff for token selection. Tokens are selected in descending probability order until the sum of their probabilities equals this value. Deprecated and ignored from Gemini 3.6 Flash / 3.5 Flash-Lite onward.",
        parameter_type=ParameterType.NUMBER,
        default_value=0.5,
        min_value=0.0,
        max_value=1.0,
        step=0.1,
        unsupported_models=sorted(_NO_SAMPLING_PARAMS),
    ),
    ParameterConfig(
        field_name="top_k",
        display_name="Top K",
        description="The maximum number of top tokens to consider when sampling. Deprecated and ignored from Gemini 3.6 Flash / 3.5 Flash-Lite onward.",
        parameter_type=ParameterType.NUMBER,
        default_value=40,
        min_value=1,
        max_value=100,
        step=1,
        unsupported_models=sorted(_NO_SAMPLING_PARAMS),
    ),
    ParameterConfig(
        field_name="max_output_tokens",
        display_name="Max Output Tokens",
        description="The maximum number of tokens to generate in the response.",
        parameter_type=ParameterType.NUMBER,
        default_value=4096,
        min_value=1,
        max_value={
            # Carbon's NON-STREAMING cap, the one GeminiClient's `chat()` path
            # is held to. Streaming reaches 65,536 and long decode 1,048,576 by
            # following `continuation_token`, neither of which is a bound this
            # parameter can express. Hydrogen does NOT share it — it allows
            # 65,536 on both paths, which is also the `default`.
            #
            # `gemini-4-argon` had the same 32,768 cap and its key was dropped
            # here when its catalog entry was removed on December 7, 2026. This
            # map is only ever read FOR A CATALOGUED MODEL — it backs the UI's
            # per-model `max_output_tokens` bound and `load_llm_models` reads it
            # per catalog entry — so an uncatalogued id never reaches the
            # `default` through this path and dropping the key is simply
            # correct, not a trade-off against the December 15 routing date.
            # What a key left behind WOULD be is a stray that
            # `assert_output_cap_map_matches_catalog` has no reason to flag,
            # since it checks that every catalogued model has a key rather than
            # the reverse.
            # Helium follows Hydrogen and Neon, not Carbon. CONTESTED figure
            # — see its catalog entry; the majority of sources and this file's
            # non-streaming convention both give 65,536.
            "gemini-helium": 65536,
            "gemini-4-carbon": 32768,
            # Neon follows Hydrogen rather than the Carbon it is derived from:
            # 65,536 on both paths. See its entry for the conflict behind this.
            "gemini-4-neon": 65536,
            "gemini-4-hydrogen": 65536,
            "gemini-3.8-flash": 65536,
            "gemini-3.6-flash": 65536,
            "gemini-3.5-flash-lite": 65536,
            "gemini-3.1-pro": 65536,
            "gemini-3.1-flash-lite": 65536,
            "default": 65536,
        },
        step=1,
    ),
]


def get_token_param_name(model: str) -> str:
    """Get the correct token parameter name for a Google model.

    All Gemini models use max_output_tokens.

    Args:
        model: The model identifier

    Returns:
        The API parameter name to use for max tokens
    """
    return "max_output_tokens"


def bills_cache_writes(model: str) -> bool:
    """Whether Google charges for writing this model's prompt cache.

    True for the models that declare ``cache_write_cost_hint``: the Gemini 4
    line and Gemini Helium. Gemini 3 and earlier write for free. The charge
    starts on January 12, 2027; this answers True before then, because Google
    accepts the opt-out early and applies it from that date. Any spelling
    ``_catalog_name`` knows is accepted, routed ids included.

    Google reports no cache-write count (``usageMetadata`` has none), so usage
    from these models cannot show what was written. The rate is declared for
    callers who estimate it.
    """
    name = _catalog_name(model)
    return name is not None and GOOGLE_MODELS[name].cache_write_cost_hint > 0


def supports_temperature(model: str) -> bool:
    """Check whether a Gemini model still honours the `temperature` parameter.

    Gemini 3.6 Flash and later (and Gemini 3.5 Flash-Lite) deprecated the
    sampling parameters. The API does NOT reject them — it accepts and silently
    ignores them — so nothing fails loudly when we send one; the request simply
    carries a field that reads as configuration and is not. Callers should omit
    `temperature` when this is False.

    Args:
        model: The model identifier (alias, or the "models/..." identifier).

    Returns:
        True when the model honours `temperature`. Defaults to True for unknown
        models so behavior matches the previous implicit default.
    """
    if model in GOOGLE_MODELS:
        return GOOGLE_MODELS[model].supports_temperature
    for config in GOOGLE_MODELS.values():
        if config.model_identifier == model:
            return config.supports_temperature
    model_lower = (model or "").lower()
    for name, config in GOOGLE_MODELS.items():
        if name in model_lower or config.model_identifier in model_lower:
            return config.supports_temperature
    # A DEPRECATED-AND-AUTO-ROUTED ID LANDS HERE, and the permissive default
    # below is wrong for it. gemini-3.7-flash and gemini-3.5-flash were dropped
    # from the catalog on October 26, 2026 because Google routes them to
    # 3.8 Flash and 3.6 Flash, but routing means they still SUCCEED, and none
    # of the lookups above can match them: no catalog name is a substring of
    # either id (`gemini-3.5-flash-lite` is longer than `gemini-3.5-flash`, so
    # even that near-miss does not fire). Falling through to True would make
    # GeminiClient send a `temperature` that the model actually answering the
    # request ignores — the silent no-op `_NO_SAMPLING_PARAMS` exists to
    # prevent. Consulting that set here keeps it authoritative for ids the
    # catalog no longer carries, rather than only for the UI's parameter list.
    #
    # THE RELEASE SUFFIX HAS TO BE STRIPPED HERE TOO, and that became load-
    # bearing when gemini-4-argon was removed on December 7, 2026. While a
    # routed id was also a CATALOG name, the substring loop above caught its
    # suffixed spellings for free: "gemini-4-argon" is a substring of
    # "gemini-4-argon-latest", so the suffixed form resolved to the entry and
    # read its supports_temperature. Once the entry goes, that loop cannot
    # match the id at all and this set is the only thing left — and an exact
    # membership test misses every suffixed spelling, falling through to the
    # permissive default. `gemini-4-argon-latest` would then have flipped from
    # False to True and started putting a `temperature` on the wire that the
    # model answering the request ignores, which is the precise no-op this
    # set exists to prevent. Both this and `_catalog_name` normalise through
    # the one `_spellings` helper, so they cannot drift on which ids name the
    # same model even though they match differently. It also closes the
    # equivalent latent gap on
    # `gemini-3.7-flash-latest` and `gemini-3.5-flash-001`, which were exposed
    # to it from the October 26, 2026 removal onward.
    if any(candidate in _NO_SAMPLING_PARAMS for candidate in _spellings(model)):
        return False
    return True


# Thinking depth: `generationConfig.thinkingConfig.thinkingLevel`, which
# GeminiClient sends from its `effort`. The scale is NOT uniform, and a level a
# model does not take is a 400, not a no-op:
#   * `minimal` exists only on 3.6 Flash and the Flash-Lite models; 3.1 Pro,
#     3.8 Flash and every Gemini 4 model reject it.
#   * `xhigh` exists only on Gemini 4 Hydrogen and Gemini 4 Neon — NOT on
#     Carbon, even though Neon is derived from Carbon.
#   * The DEFAULT differs too, which is why sending a level matters: 3.1 Pro,
#     Hydrogen and Neon default to `high`, Argon, Carbon, 3.8 Flash and 3.6
#     Flash to `medium`, the Flash-Lite models to `minimal`. A request that
#     omits the level on 3.1 Pro thinks at full depth before its first output
#     token.
# Sources: Google's "Controlling thinking" page (levels-supported table, read
# November 19, 2026) for 3.1 Pro, 3.1/3.5 Flash-Lite, 3.6 and 3.8 Flash and
# Argon; the Carbon, Neon and Hydrogen entries above (their launch notes) for
# those three. Keep the keys in step with `GOOGLE_MODELS`:
# `test_every_catalogued_model_declares_its_thinking_levels` fails otherwise.
_THINKING_LEVELS_BY_MODEL: Dict[str, tuple] = {
    # Helium takes BOTH ENDS and is the only model here that does: it keeps
    # Hydrogen's `xhigh` AND restores `minimal`, which every Gemini 4 model
    # 400s on. Default is HIGH, as on Hydrogen and Neon. So an effort sweep
    # ported from Hydrogen never reaches this model's floor, and one ported
    # from Carbon fails at both ends.
    "gemini-helium": ("minimal", "low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    # Neon takes Hydrogen's four levels and Hydrogen's HIGH default, NOT the
    # LOW/MEDIUM/HIGH-with-MEDIUM-default scale of the Carbon it is derived
    # from. So `xhigh` is valid here and a 400 on Carbon, and a request that
    # omits the level thinks harder on Neon than on Carbon.
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "gemini-3.6-flash": ("minimal", "low", "medium", "high"),
    "gemini-3.5-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-3.1-pro": ("low", "medium", "high"),
    "gemini-3.1-flash-lite": ("minimal", "low", "medium", "high"),
}

# Every level any Gemini model takes, in rising order.
THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")

# Ids Google deprecated and silently routes to another model (see the removal
# note above): a request naming one is answered by the target, so the target's
# scale is the one that applies.
_ROUTED_MODEL_IDS = {
    # From December 15, 2026 (Gemini API changelog, December 3, 2026). Carbon's
    # scale is the same LOW/MEDIUM/HIGH that Argon's own entry declared, so this
    # mapping does not change what `thinking_levels()` answers for the id — it
    # keeps answering correctly after the catalog entry was removed.
    "gemini-4-argon": "gemini-4-carbon",
    "gemini-3.7-flash": "gemini-3.8-flash",
    "gemini-3.5-flash": "gemini-3.6-flash",
}


# A release suffix on a catalogued (or routed) id: `-preview`, a dated preview
# (`-preview-09-2026`, `-preview-05-06`), `-preview-customtools` (3.1 Pro with
# a tool-use tuning, same scale), `-latest`, or a three-digit version (`-001`).
# Each names the same model, so it takes that model's thinking scale. Any
# other tag is left unmatched on purpose, because a suffix can name a
# DIFFERENT model with its own scale: `gemini-3.1-flash-lite-image` takes only
# `minimal` and `high`, and a `-preview-tts` would be another model again.
_RELEASE_SUFFIX = re.compile(r"-(?:preview(?:-\d{2}-\d{2,4}|-customtools)?|latest|\d{3})$")


def _spellings(model: str) -> tuple[str, str]:
    """The two forms of ``model`` a catalog lookup has to try: the id with any
    ``models/`` prefix and case dropped, and that id with its release suffix
    (`_RELEASE_SUFFIX`) stripped.

    ONE COPY ON PURPOSE. `_catalog_name` and `supports_temperature` disagree
    about how to MATCH an id — the former exactly, the latter by substring,
    because a wrong thinking level is a 400 while a stray `temperature` is a
    silent no-op — but they must agree about which spellings name the same
    model. They held two copies of this normalisation until December 7, 2026,
    and the drift risk was not hypothetical: `supports_temperature` was missing
    the suffix strip entirely, so every suffixed spelling of a
    deprecated-and-routed id (`gemini-4-argon-latest`,
    `gemini-3.7-flash-latest`) fell through to the permissive default the
    moment its catalog entry was removed. Changing one normaliser and not the
    other is what reintroduces that, so there is only one to change.
    """
    name = (model or "").lower().removeprefix("models/")
    return name, _RELEASE_SUFFIX.sub("", name)


def _catalog_name(model: str) -> Optional[str]:
    """The catalog entry a request for ``model`` is answered by, or None.

    Matches the alias, the ``models/...`` identifier, a routed id, and any of
    those with a release suffix (`_RELEASE_SUFFIX`). Deliberately not a
    substring match, unlike `supports_temperature`: a wrong scale here is a
    400, not a silently ignored field.
    """
    for candidate in _spellings(model):
        if candidate in GOOGLE_MODELS:
            return candidate
        if candidate in _ROUTED_MODEL_IDS:
            return _ROUTED_MODEL_IDS[candidate]
    return None


def thinking_levels(model: str) -> tuple:
    """The `thinkingLevel` values ``model`` accepts, or ``()`` when the
    catalog does not know the model (the level is then not sent)."""
    return _THINKING_LEVELS_BY_MODEL.get(_catalog_name(model) or "", ())


# Effort names that ask for less thinking than any Gemini scale starts at:
# OpenAI's `none`, and `minimal` on a model whose floor is `low` (3.1 Pro,
# 3.8 Flash, every Gemini 4 model). Dropping them would leave the model at its
# DEFAULT, which on 3.1 Pro, Hydrogen and Neon is `high` -- the opposite of
# what was asked -- so they go to the model's lowest level instead.
_BELOW_THE_SCALE = ("none", "minimal")


def thinking_level_for(model: str, effort: Optional[str]) -> Optional[str]:
    """The `thinkingLevel` GeminiClient sends for ``effort`` on ``model``, or
    None to send none (the model then runs at its default).

    An effort on the model's scale is sent as is. One below the scale
    (`_BELOW_THE_SCALE`) is sent as the model's lowest level. Anything else --
    a level above the scale (`xhigh` on 3.1 Pro, Claude's `max`), or any
    level on an uncatalogued model -- is not sent: raising it to the top level
    would be a cost nobody asked for, and the default is never above `high`.
    """
    levels = thinking_levels(model)
    # The shared normalisation (`models.effort`), so a stored "Medium" maps
    # to what GeminiClient sends.
    effort = normalize_effort(effort)
    if not effort or not levels:
        return None
    if effort in levels:
        return effort
    if effort in _BELOW_THE_SCALE:
        return levels[0]
    return None
