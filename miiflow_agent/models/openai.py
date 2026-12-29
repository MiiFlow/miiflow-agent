"""OpenAI model configurations."""

from dataclasses import replace
from typing import Dict

from .base import ModelConfig, ParameterConfig, ParameterType

# O-series reasoning models that use max_completion_tokens instead of max_tokens.
# Currently empty: o3 was retired after its June 2026 deprecation; the GPT-5.x
# reasoning models are tracked separately in _GPT5_MODELS below.
_REASONING_MODELS: set[str] = set()

# GPT-5.x reasoning models (use max_completion_tokens, no temperature). GPT-5.6
# Pro is an execution mode on these model ids, not a separate model slug.
#
# Deliberately absent: THE CYBER TIER, which is now TWO models rather than one.
# Both are purpose-trained cybersecurity models gated behind OpenAI's Daybreak
# programme — provisioned to approved defenders, with no self-serve route — so
# either would 404 for every key this catalog serves.
#
#   * gpt-5.6-cyber ($12.50/$75), the original.
#   * gpt-6-cyber ($20 input / $2 cached input / $100 output, with cache writes
#     at $25 for 30-minute retention and $50 for 12-hour), NEW at the
#     November 9, 2026 audit. Announced November 5, 2026, built on GPT-6 Astra,
#     and the first model OpenAI rates "Critical" for cybersecurity under its
#     own preparedness framework — 48.5% on ExploitGym against GPT-5.6 Cyber's
#     32.1%. It is reached as `gpt-6-cyber` over the RESPONSES API only, and no
#     Batch, Flex or Priority rate is published for either cyber model.
#
# THE GATE IS TIGHTER than gpt-5.6-cyber's, which is why a published rate card
# is not an add trigger here either: access needs Daybreak Red membership AND
# separate per-model approval on top of it, plus identity verification, legal
# attestations and IP allowlisting, and OpenAI says it will widen to all
# Daybreak Red customers only over time. One costing trap worth stating because
# the two ids share a base model: $20/$100 is DOUBLE plain Astra's $10/$50, so
# pricing a cyber call off Astra's hints under-bills it by half — the same
# shape as the GPT-6 Rosalind note below, where the multiple is 1.5x instead.
#
# ADD EITHER ONLY IF an org this catalog serves is onboarded to Daybreak — and
# for gpt-6-cyber, approved for that model specifically — and confirm the rate
# in that org's own console first: every figure above is search-result
# corroboration of OpenAI's pricing page, which this environment cannot read.
#
# Also deliberately absent, and NEW at the November 4, 2026 audit:
# GPT-6 ROSALIND RESEARCH (`gpt-6-rosalind`). This is the one OpenAI catalog
# event in the week to November 4 and it needs the same treatment gpt-5.6-cyber
# gets, for the same reason: it is GATED, not self-serve. OpenAI began it as a
# two-week admin preview for Enterprise organizations on October 30, 2026 and
# access runs through a TRUSTED-ACCESS PROGRAMME for organizations approved for
# Rosalind Research, for internal research by authorized users only — there is
# no switch an ordinary paid key can flip, and it does not appear in ChatGPT's
# model picker at all. So an entry here would 404 for every key this catalog
# serves.
#
# What makes it worth recording rather than ignoring is that it is FURTHER along
# than the other gated models: unlike gpt-5.6-cyber it now has a published rate
# card. OpenAI's API pricing page, read on November 1, 2026, lists
# `gpt-6-rosalind` at $15 input / $1.50 cached input / $75 output per 1M for
# prompts up to 272K input tokens — exactly 1.5x GPT-6 Astra's $10/$1/$50, which
# matches the independent description of it as Astra's weights with a looser
# biology refusal boundary rather than a separately trained model. The same
# rates appear on OpenAI's Enterprise ChatGPT rate card. Treat that figure as
# corroborated but NOT first-party-read: every openai.com host is still refused
# from this environment (see the egress note below), and two write-ups that
# checked the page on October 31 reported NO `gpt-6-rosalind` row at all while a
# third read $15/$75 off it the same day, so the row appears to have landed
# between October 31 and November 1. One further gap, flagged by a secondary
# source and not resolved anywhere first-party: OpenAI has not stated whether a
# call to this id bills at the Rosalind rate or at Astra's. That is one more
# reason not to carry it — an entry would have to pick, and picking wrong
# mis-bills by 1.5x.
#
# The ADD TRIGGER is therefore narrower than "it got a price": add it only when
# an org this catalog serves is admitted to the Rosalind Research programme, and
# confirm the billing question above in that org's own console before trusting
# the $15/$75 hints. Do NOT add it on the strength of the pricing row alone.
#
# Also deliberately absent: gpt-live-1 (released September 10, 2026). It is a
# full-duplex VOICE front end billed per MINUTE ($0.05/min) that delegates the
# reasoning to whatever model sits behind it — it has no token prices and does
# not take a chat-completions request, so a ModelConfig here (whose whole
# contract is per-token pricing plus a token_param_name) cannot describe it.
#
# Also deliberately absent: THE DECISIONS API, which went generally available
# on October 22, 2026. It is not a model and has no model slug of its own — the
# changelog's pricing table names gpt-6-luna as the model underneath it, which
# is already catalogued below — but it is listed here because its rate card
# looks like a model's and does not fit one: $0.10 per 1M input tokens, $0.01
# per 1M cached input, and NO OUTPUT-TOKEN CHARGE AT ALL. A ModelConfig cannot
# express a zero output price (every consumer multiplies output tokens by
# output_cost_hint), and an entry carrying gpt-6-luna's $0.50 output rate for
# Decisions traffic would over-bill it outright. If Decisions usage ever needs
# costing, it belongs in the per-request pricing layer beside the long-context
# surcharge below, not as a row in this catalog.
#
# Also deliberately absent: gpt-6-astra-law (Astra for Law, launched
# September 17, 2026, re-checked October 19, 2026 and still API-unlisted). It is GPT-6 Astra plus legal instructions and a Legal
# Search Index tool — a configuration of Astra, not a new base model — reached
# today through ChatGPT and a "Trusted Access" programme for law firms. OpenAI
# names `gpt-6-astra-law` as the coming API id but has published neither a date
# nor a price, so there is nothing to price and the id would 404. Re-checked at
# the October 19, 2026 audit and still unlisted — OpenAI's Astra for Law page
# still says API access is "coming soon", and the id does not appear in the API
# model list under that spelling or any other. Do NOT price it off plain
# Astra's $10/$50 when it does land: OpenAI has not published a legal-model API
# rate, and the two need not match. With GPT-6.1 Astra cancelled (below) it
# remains the most likely OpenAI addition at the next audit.
#
# Also deliberately absent: gpt-realtime-2.1 and gpt-realtime-2.1-mini
# (released July 6, 2026; OpenAI named the mini as the replacement for the
# retiring text-to-speech models in its October 1, 2026 notice, which is why
# they surface in October release coverage rather than being new). They are
# Realtime API models over a WebSocket session, and they are priced on FOUR
# separate token rates — audio in/out and text in/out, $32/$64 and $4/$24 per
# 1M on the full model, $10/$20 and $0.60/$2.40 on the mini. ModelConfig
# carries ONE input/output pair, so any entry here would have to pick a
# modality and would misprice every request in the other one. Same reason
# gpt-live-1 is excluded, one step less clear-cut: these do have per-token
# prices, just more of them than this schema has fields.
#
# Also deliberately absent: gpt-6-luna-pro and gpt-6-sol-pro. Third-party
# catalogues list these as models; OpenAI does not. They are the same ids served
# with `reasoning.mode: "pro"`, the same shape GPT-5.6 Pro uses, so they are an
# execution mode on `gpt-6-sol` / `gpt-6-luna` rather than slugs to send.
#
# Also deliberately absent: the ULTRAFAST speed tier announced at DevDay on
# September 29, 2026 (faster in the API at 6x the standard price — $60/$300 on
# Astra, $12/$60 on GPT-6.1 Sol). It is `service_tier: "ultrafast"` on an
# existing model id, not a model. Note this makes THREE speed tiers with three
# different shapes: standard, the `-fast` SUFFIX on the id (2x/2x, stripped by
# `_base_model_name`), and this `service_tier` value. A
# `gpt-6-astra-ultrafast` or `gpt-6.1-sol-ultrafast` id would 404.
#
# Both are live as of the October 12, 2026 audit: GPT-6 Astra Ultrafast shipped
# at DevDay, and GPT-6.1 Sol Ultrafast — "promised in the coming days" at the
# October 5, 2026 audit — rolled out on October 8, 2026 across the API, Codex
# and ChatGPT Work at
# $12/$60 per 1M (OpenAI quotes up to 8x standard Sol throughput). API access
# is open to developers; the ChatGPT and Codex side is gated to Pro 500,
# enterprise and education. Because the tier multiplies BOTH prices by exactly
# 6 on both models, a consumer that wants to bill it can scale the catalog
# hints rather than carry duplicate entries — the same shape as
# LONG_CONTEXT_*_MULTIPLIER below, and the reason this stays out of the
# catalog rather than becoming two more ModelConfigs.
#
# gpt-5.4-nano is on a shutdown clock: deprecated October 1, 2026, removed from
# the API April 1, 2027, replacement gpt-6-luna. It stays in this set (and in the
# catalog) until then so pinned workloads keep resolving, and comes out of both —
# plus the `max_completion_tokens` map below — at the first audit after that date.
# gpt-5.4-cyber, retired in the same window, was never catalogued here.
_GPT5_MODELS = {
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.4",
    "gpt-5.4-pro",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
}

# GPT-6 shares one parameter contract, which is NOT the GPT-5.6 one: the family
# drops `temperature`, `top_p`, `top_logprobs`, `logprobs` and
# `prompt_cache_retention` outright (the replacement is
# `prompt_cache_options.ttl`, e.g. "30m"). `-fast` is a latency variant of the
# same id (2x speed, 2x price), not a separate model; pro is `reasoning.mode`,
# the same shape GPT-5.6 uses, so neither gets its own catalog entry.
#
# The EFFORT SCALE is the one thing that is not uniform across the family, which
# is why Astra, the Sol/Luna tier and GPT-6.1 are separate sets rather than one:
# Astra dropped `none` (and `minimal`) and returns a 400 on either, while Sol and
# Luna — released nineteen days later — accept `none` and in fact REQUIRE it to
# call function tools over Chat Completions. Folding them into one set would
# advertise `none` on Astra (a guaranteed 400) or withhold it from Sol/Luna
# (which forces every tool call onto the Responses API for no reason).
_GPT6_ASTRA_MODELS = {
    "gpt-6-astra",
}
# GPT-6 Sol and GPT-6 Luna, generally available September 22, 2026. There is no
# GPT-6 Terra: OpenAI did not carry the GPT-5.6 mid tier into the GPT-6 release,
# so that family is Astra (flagship) > Sol > Luna. The mid tier came back one
# generation later as `gpt-6.1-terra` (October 26, 2026, below) — a 6.1 id, not
# a 6 one, so `gpt-6-terra` still 404s.
_GPT6_SOL_LUNA_MODELS = {
    "gpt-6-sol",
    "gpt-6-luna",
}
# GPT-6.1. Two models, and they do NOT share an effort scale, which is why this
# tier is split into two sets below rather than left as one:
#
#   * `gpt-6.1-sol`   — generally available September 29, 2026. Takes ASTRA's
#     effort scale, not the one belonging to the tier whose name it shares:
#     `none` and `minimal` are rejected. Because `none` is what Chat Completions
#     needs to call function tools, dropping it means tool calling on this model
#     is Responses-only in practice, exactly as on Astra.
#   * `gpt-6.1-terra` — generally available October 26, 2026. Puts `none` BACK,
#     so it has all six levels: none, low, medium (default), high, xhigh, max.
#     It is the only GPT-6.1 model that can call function tools over Chat
#     Completions, and the first mid tier since GPT-5.6 Terra.
#
# Folding Terra in with Sol would withhold `none` from a model that accepts it —
# and the client DROPS a level the catalog does not list (see
# `reasoning_effort_levels`), so a configured `effort="none"` would silently
# vanish rather than be sent. Folding either into `_GPT6_ASTRA_MODELS` would
# instead put them in a set named for a different model and quietly claim
# `reasoning.mode: "pro"` works here, which OpenAI documents for neither.
#
# There is still no GPT-6.1 Astra — OpenAI cancelled it over internal safety
# findings (deceptive behaviour), confirmed at DevDay on September 29 — and no
# GPT-6.1 Luna. The capability ceiling moved anyway, twice: GPT-6.2 Astra took
# it on November 17, 2026 and GPT-6.3 Astra on December 11, 2026 (both below),
# so `gpt-6-astra` is no longer the ceiling and `gpt-6.1-astra` /
# `gpt-6.1-luna` would still 404. `gpt-6-luna` stays the cheap tier and
# `gpt-6.1-terra` the mid tier — the 6.2 release covered Astra and Sol only
# and the 6.3 release covered Astra alone.
_GPT61_SOL_MODELS = {
    "gpt-6.1-sol",
}
_GPT61_TERRA_MODELS = {
    "gpt-6.1-terra",
}
_GPT61_MODELS = _GPT61_SOL_MODELS | _GPT61_TERRA_MODELS
# GPT-6.2, generally available November 17, 2026: Astra and Sol together, with
# no Terra and no Luna, so `gpt-6.2-terra` and `gpt-6.2-luna` 404.
#
# ONE SET FOR BOTH, unlike GPT-6.1, because here the two models DO share an
# effort scale: both reject `none` (and `minimal`) with a 400 and run low
# through max, defaulting to medium. That is Astra's scale and GPT-6.1 Sol's,
# not GPT-6 Sol/Luna's — so tool calling on either 6.2 model is Responses-only
# in practice, exactly as on those two, and splitting the tier in two would
# buy nothing. The rest of the GPT-6 parameter contract is unchanged:
# temperature, top_p, top_logprobs and logprobs are removed, and
# `prompt_cache_retention` is replaced by `prompt_cache_options.ttl`.
_GPT62_MODELS = {
    "gpt-6.2-astra",
    "gpt-6.2-sol",
}
# GPT-6.3, generally available December 11, 2026: ASTRA ONLY. There is no
# GPT-6.3 Sol, Terra or Luna — OpenAI's own FAQ for the release says so
# explicitly for Sol, and no write-up names a Terra or Luna id — so
# `gpt-6.3-sol`, `gpt-6.3-terra` and `gpt-6.3-luna` all 404 and `gpt-6.2-sol`
# remains the Sol tier to steer to.
#
# It keeps the 6.2 effort scale (low through max, `none`/`minimal` a 400), so
# tool calling is Responses-only here as well, and it keeps the rest of the
# GPT-6 parameter contract. It is a separate set from `_GPT62_MODELS` rather
# than an addition to it because the two tiers are no longer interchangeable in
# one respect that is about to matter: 6.3 introduces PERSISTENT REASONING, for
# which OpenAI's model page says to OMIT reasoning effort entirely rather than
# pass a level. This catalog cannot express "omit the parameter" as an effort
# option — `reasoning_effort_levels` returns a list of values the client sends
# one of — so persistent mode is documented in the entry and deliberately not
# surfaced as a level. Keep the set distinct so the audit that does surface it
# (if OpenAI makes `persistent` a real effort value) does not have to split
# 6.2 and 6.3 apart first.
_GPT63_MODELS = {
    "gpt-6.3-astra",
}
_GPT6_MODELS = (
    _GPT6_ASTRA_MODELS
    | _GPT6_SOL_LUNA_MODELS
    | _GPT61_MODELS
    | _GPT62_MODELS
    | _GPT63_MODELS
)
# The family alias. Kept beside the catalog entry rather than only inside
# `is_gpt6_model`, because every per-model answer (the surcharge, the rejected
# parameters) has to agree about it: a spelling one helper calls GPT-6 and
# another does not is how a request goes out carrying a parameter the model
# rejects.
_GPT6_ALIASES = {"gpt-6"}
_GPT6_ALL = _GPT6_MODELS | _GPT6_ALIASES

# Models whose reasoning-tier contract applies: max_completion_tokens, no
# temperature, a reasoning_effort scale, verbosity.
_REASONING_TIER_MODELS = _GPT5_MODELS | _GPT6_MODELS

_GPT56_MODELS = {
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
}
_GPT55_STANDARD_MODELS = {"gpt-5.5"}
_GPT54_STANDARD_MODELS = {"gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"}
_GPT_PRO_MODELS = {"gpt-5.5-pro", "gpt-5.4-pro"}
# The only NON-reasoning models left in this catalog, and BOTH NOW HAVE A
# SHUTDOWN DATE. OpenAI notified developers on October 14, 2026 that the GPT-4
# series leaves the API on JANUARY 14, 2027, naming `gpt-6-luna` as the
# replacement; the notice covers `gpt-4.1` and `gpt-4.1-mini` (both the dateless
# ids and their `-2025-04-14` snapshots) along with GPT-4o and GPT-4o mini, and
# fine-tuned derivatives follow their base model's date. Three months, not the
# six OpenAI's policy promises for a generally available model — the same
# shortfall the gpt-5.4-cyber note below records, so do not plan migrations off
# the stated minimum.
#
# This reverses what every audit through October 12, 2026 recorded here: that
# the 4.1 pair was superseded but NOT expiring, and that the October dates
# circulating for it traced to ChatGPT's February 13, 2026 retirement or to
# Microsoft Foundry's October 14, 2027 retirement of FINE-TUNED deployments.
# Those two remain true and remain different events; what changed is that
# OpenAI has now published an API shutdown of its own. Azure is still on its
# own clock — its retirement page lists April 14, 2027 for the same four models
# — so a deployment reached through Azure does not stop on January 14.
#
# Keep both entries until the shutdown so pinned workloads keep resolving, then
# drop them at the first audit after January 14, 2027. gpt-4.1-nano was removed
# at the September 29, 2026 audit under its own earlier October 23, 2026
# shutdown and is not affected by this notice — THAT DATE HAS NOW PASSED (the
# October 26, 2026 audit confirmed it, three days after the fact), so the model
# is gone from the API and its early removal from this catalog was correct. It
# is also the one worked example here of a shutdown date that arrived on
# schedule, which is the reason to treat January 14 as firm rather than as
# another floor that will slip.
#
# When these two do go, so does every OpenAI model that takes `temperature`,
# `max_tokens`, `frequency_penalty` and `presence_penalty` — the audit that
# removes them must also drop those four ParameterConfigs rather than leave
# the UI offering controls no remaining model accepts. That audit now has a
# date to be scheduled against rather than an open question.
#
# Both the October 23 and the January 14 dates rest on search results quoting
# OpenAI's deprecations page: every openai.com host (platform, developers,
# help) is refused by this environment's egress policy — a 403 from the proxy,
# not a timeout — so no audit run from here can read the page itself. The
# January 14, 2027 date is corroborated across several independent write-ups
# that each quote the page's "2026-10-14: GPT-4 series model deprecations"
# section, which is why it is written into the entries below where a single
# source would not have been enough.
#
# THE EGRESS BLOCK STILL HOLDS as of the October 30, 2026 audit: platform,
# developers and help openai.com all fail to resolve from this environment, so
# that audit confirmed OpenAI's lineup from search results quoting the official
# changelog, model and pricing pages rather than from any of them directly.
#
# The October 30 audit found ONE new model, and it is the kind this file has
# been wrong about before: GPT-6.1 TERRA, generally available October 26, 2026,
# four days before the audit ran. It is catalogued below. Two things it breaks
# that were written here as settled:
#   * The GPT-5.6 Terra entry said the mid tier had no GPT-6 successor and that
#     OpenAI "shipped Astra, Sol and Luna and no Terra". True of GPT-6; the
#     tier came back at 6.1. That entry is now marked legacy against it.
#   * `_GPT61_MODELS` was one model with Astra's effort scale. It is now two
#     models with DIFFERENT scales — Terra restores `none` — so the set is
#     split. See the comment above `_GPT61_SOL_MODELS`.
# Its rates ($1 input / $0.05 cached / $1.25 cache write / $5 output, and 2x
# input / 1.5x output past 272K) are corroborated across several independent
# write-ups that each quote OpenAI's model page, the same standard the January
# 14, 2027 GPT-4 shutdown date rests on, because the page cannot be read here.
#
# No price moved on any existing entry and no new shutdown was published in the
# week to October 30, so every other rate in this file is carried forward on the
# October 19 first-party confirmation rather than re-verified. Still excluded for
# the reasons recorded above: the Decisions API (GA October 22, on gpt-6-luna),
# the Ultrafast service tier, gpt-6-astra-law, and gpt-5.6-cyber.
#
# The NOVEMBER 2, 2026 audit found NO new model and NO price change: GPT-6.1
# Terra (October 26) is still OpenAI's newest, GPT-6 Astra is still the
# capability ceiling, and nothing newer than the 6.1 tier exists — no GPT-6.2,
# and still no GPT-6.1 Astra (cancelled). The egress block holds unchanged, so
# that audit again worked from search results quoting the official changelog,
# model and pricing pages. Two shutdown dates were re-checked and are still in
# the future, so no entry was dropped: gpt-4.1 and gpt-4.1-mini on January 14,
# 2027, and gpt-5.4-nano on April 1, 2027.
#
# The NOVEMBER 4, 2026 audit changed no catalogued entry either: GPT-6.1 Terra
# is still OpenAI's newest GENERALLY AVAILABLE model, GPT-6 Astra is still the
# ceiling — re-confirmed against OpenAI's own developer docs as quoted in search
# results, which still call Astra "OpenAI's most capable model" at $10/$50 — and
# no price moved on any entry. It found ONE catalog event, GPT-6 Rosalind
# Research, which is gated and is excluded with its reasoning and its add
# trigger recorded above. The egress block holds: platform, developers and
# plain openai.com all still fail to resolve here, so this audit too worked from
# search results quoting the official changelog, deprecations, model and pricing
# pages.
#
# ONE THING THE NEXT AUDIT SHOULD EXPECT TO FIND: press reporting on November 3,
# 2026 says new OpenAI models could ship as soon as FRIDAY, NOVEMBER 6, 2026,
# named only as Astra-, Sol- and Cyber-line releases with no versions, ids or
# prices. OpenAI has confirmed nothing, so nothing is written into the catalog
# from it — but an audit running after November 6 should look for an Astra
# successor specifically, because GPT-6 Astra's entry says in terms that
# GPT-6.1 Astra was CANCELLED and not to hold migrations for it. If an Astra-line
# model does land, that sentence is the one that goes stale first.
#
# A THIRD SHUTDOWN DATE WAS CHECKED AND DOES NOT TOUCH THIS CATALOG, recorded so
# a later audit does not have to re-derive it. OpenAI's deprecations page
# carries a June 11, 2026 notice removing six older snapshots from the API on
# DECEMBER 11, 2026: gpt-5-2025-08-07, gpt-5-mini-2025-08-07,
# gpt-5-nano-2025-08-07, gpt-5-pro-2025-10-06, o3-2025-04-16 and
# o3-pro-2025-06-10, replacements in the GPT-5.6 family. Every one of them is a
# DATED GPT-5 or o-series snapshot, and this catalog carries none of them — the
# GPT-5.x entries below are gpt-5.4 and gpt-5.5, which are different models, not
# snapshots of gpt-5 — so December 11 needs no action here. Do not read "GPT-5
# deprecations" in a summary as reaching gpt-5.4 or gpt-5.5: neither appears on
# the deprecations page, and `_matches_model_family` only ever matches a
# snapshot of an id this file lists.
#
# ONE DEADLINE IS NOW CLOSE, and it is a PRICE, not a retirement:
# gpt-5.6-sol's $4/$20 below is promotional — OpenAI's wording is "through at
# least November 21, 2026" — against a $5/$30 list price it was cut from on
# August 21, 2026. SEVENTEEN DAYS OUT as of the November 4, 2026 audit, and the
# nearest date AFFECTING A CATALOGUED ENTRY — which is the scope this claim is
# made in, because two other dates in this file fall between it and the next
# such date. One of them is this very promotion's single-sourced November 30
# alternate end (below), which is the same event as this date rather than a
# separate one; the other is the December 11, 2026 shutdown of six GPT-5/o3
# snapshots this catalog does not carry (above), which reaches no entry at all.
# After those, the next date that does reach an entry is gpt-4.1's January 14,
# 2027 shutdown.
# An audit running after November 21 must re-check the rate before
# carrying the hints forward: if the promotion lapses and this file is not
# updated, every gpt-5.6-sol request bills 20% under on input and 33% under on
# output. Note that "at least" is doing real work in OpenAI's wording — the
# promotion may simply be extended, as Anthropic's Sonnet 5 introductory rate
# was, so the date is a RE-CHECK trigger and not a scheduled edit; do not raise
# the hints to $5/$30 on November 22 without confirming the rate first. One
# secondary report claims a customer email puts the end at November 30, 2026
# instead; it is a single uncorroborated source and the documented date is still
# November 21, so treat November 21 as the trigger and November 30 as a hint
# that the answer may be "extended" rather than "lapsed". The same caution does
# not apply to gpt-6-sol, gpt-6-luna or gpt-6.1-terra, whose rates are
# standard.
#
# THE NOVEMBER 9, 2026 AUDIT RESOLVED THE NOVEMBER 6 PREDICTION ABOVE, and the
# answer is that the general-purpose half of it did not happen. The reporting was
# real — The Information had next-generation Astra-, Sol- and Cyber-line models
# as soon as Friday, November 6 — and ONE of the three landed: GPT-6 CYBER,
# announced November 5, which is catalogued nowhere here because it is
# Daybreak-gated (see the cyber-tier note above, which this audit rewrote to
# cover it). The other two did not ship. There is still NO GPT-6.2 of any line:
# no OpenAI announcement, no preview, no model id, no published price, and
# November 6 passed without one. GPT-6.1 Terra (October 26) therefore remains
# OpenAI's newest generally available model and GPT-6 Astra remains the
# capability ceiling — so the sentence in Astra's entry saying GPT-6.1 Astra was
# CANCELLED and not to hold migrations for it still stands. This audit went
# looking specifically for the Astra successor that would have made it stale,
# which is what the prediction above asked for, and did not find one.
#
# TWO LEAK ARTEFACTS TO NOT ACT ON, recorded because both look like evidence and
# neither is. The name `gpt-6.2-sol` has been seen in a screenshot of GOOGLE
# CLOUD'S QUOTA SETTINGS posted on X — a third-party console listing a string,
# not OpenAI publishing an id. And one reseller (CometAPI) runs a GPT-6.2 Sol
# product page quoting a November 5, 2026 release and $60 per 1M input, which
# contradicts every other source, matches no OpenAI tier, and is a reseller's
# markup page rather than a rate card. Neither is grounds for an entry: an id
# this catalog cannot call is a 404, and a wrong price is worse than a missing
# model.
#
# >>> SUPERSEDED BY THE NOVEMBER 23, 2026 AUDIT — READ THIS BEFORE THE THREE
# >>> PARAGRAPHS ABOVE. GPT-6.2 SHIPPED on November 17, 2026: `gpt-6.2-astra`
# >>> and `gpt-6.2-sol` are both catalogued below. So "There is still NO GPT-6.2
# >>> of any line" and the instruction not to act on the `gpt-6.2-sol` name are
# >>> HISTORY, not current guidance, and GPT-6 Astra is no longer the capability
# >>> ceiling. The paragraphs are kept rather than deleted because the reasoning
# >>> they record was VINDICATED on both halves and is worth reusing: the quota
# >>> screenshot's *name* turned out to be real, which is why a name alone still
# >>> is not an add trigger — the entry needs a callable id and a rate card, and
# >>> waiting cost nothing. The reseller's *price* turned out to be wrong by
# >>> 7.5x: GPT-6.2 Sol is $2 per 1M input, not $60. Had this file taken the
# >>> CometAPI page as evidence it would have over-billed every Sol request
# >>> thirtyfold for eighteen days. Treat the next such pair the same way.
#
# NO PRICE MOVED on any entry in the week to November 9. The rates were
# re-corroborated against write-ups quoting OpenAI's pricing page, which still
# shows gpt-6-astra at $10/$1/$50, gpt-6.1-terra at $1/$0.05/$5 and gpt-5.6-sol
# at $4/$0.40/$20. That last one is the promotion tracked below: it is now
# TWELVE DAYS from its "through at least November 21, 2026" date and still the
# nearest date affecting a catalogued entry. One aggregator (modelpricing.ai)
# already lists gpt-5.6-sol at the pre-promotion $5/$30 — a single source
# contradicting both the official page and every other tracker, so it is NOT
# evidence the promotion lapsed early, but it is the shape the real signal will
# take, so weigh the next such claim against the official page rather than
# against this file.
#
# ONE WATCH ITEM FOR THE NEXT AUDIT: OpenAI has a "Cyber at the Frontier"
# livestream scheduled for NOVEMBER 12, 2026. Expect cyber-tier news rather than
# a general-purpose model, which on this file's reasoning means another excluded
# gated entry rather than a catalog addition — but check, because the GPT-6
# Cyber announcement itself arrived exactly that way, five days before this
# audit.
#
# THE EGRESS BLOCK HOLDS, unchanged: platform, developers and plain openai.com
# all still fail to resolve from this environment, so this audit too worked from
# search results quoting the official changelog, pricing and model pages.
# Anthropic's platform.claude.com remains the only provider documentation
# readable here.
# THE NOVEMBER 16, 2026 AUDIT CHANGED NO MODEL AND NO PRICE IN THIS FILE, and
# the two other provider catalogs in this package BOTH gained models in the same
# window — Claude Fable 5.2 on November 9 and Gemini 4 Carbon and Gemini 4
# Hydrogen on November 10 and 12. OpenAI shipped no generally available model in
# that week. GPT-6.1 Terra (October 26) is still OpenAI's newest GA model, GPT-6
# Astra is still the capability ceiling, and the cancelled-GPT-6.1-Astra
# sentence in Astra's entry still stands. There is still no GPT-6.2 of any line.
#
# THE NOVEMBER 12 WATCH ITEM THE LAST AUDIT SET IS RESOLVED, and it resolved the
# way that audit predicted: OpenAI's "Cyber at the Frontier" livestream shipped
# PRODUCTS, NOT AN API MODEL. The announcements were Daybreak Red Team (agentic
# penetration testing, early-access waitlist, no published pricing), Daybreak
# Defense Factory (investigates findings and drafts patches for human review),
# and Daybreak for Frontline Defenders, a $1B subsidised-access initiative. None
# of them is a model id and none of them is callable with an API key, so none
# belongs here. GPT-6 Cyber, announced a week earlier on November 5, is what
# they run on, and it stays excluded on the Daybreak-gating reasoning recorded
# at the top of this file.
#
# ONE UNVERIFIED CLAIM FROM THAT EVENT, NOT TO ACT ON: one security-press report
# describes an UNRELEASED cyber model scoring 77.0% on ExploitGym, against GPT-6
# Cyber's 48.5%. No OpenAI announcement, no id, no price, no availability. It is
# the same shape as the `gpt-6.2-sol` quota-screenshot artefact recorded above:
# a number without a callable model behind it. Record, do not catalogue.
#
# NO PRICE MOVED on any entry in the week to November 16; the rates were
# re-corroborated against write-ups quoting OpenAI's pricing page, which still
# shows gpt-6-astra at $10/$1/$50, gpt-6.1-terra at $1/$0.05/$5 and gpt-5.6-sol
# at $4/$0.40/$20. THE GPT-5.6 SOL PROMOTION IS NOW FIVE DAYS FROM ITS
# "through at least November 21, 2026" FLOOR and is the nearest date affecting
# anything in this file. Its entry below now spells out what to do when the date
# passes, and the short version is: nothing, on the calendar alone. The floor is
# a commitment to hold the price until then, not a commitment to raise it after,
# and OpenAI publishes no post-promotional rate — so the hints change when a new
# rate is OBSERVED, not when November 21 arrives. This is the same distinction
# the Anthropic file draws about retirement floors, where Haiku 4.5 is now
# thirty-two days past its own floor and still Active and still priced.
#
# THE NEXT DATE AFTER THAT IS JANUARY 14, 2027: gpt-4.1 and gpt-4.1-mini leave
# the API, replacement gpt-6-luna, re-confirmed on OpenAI's deprecations page in
# this audit along with the GPT-4o pair and the rule that fine-tunes follow
# their base model's date. Also re-confirmed and NOT ours: OpenAI shuts down
# Agent Builder, the Evals platform and the v1/prompts API on November 30, 2026
# — platform surfaces, not models, so no entry here is affected. gpt-5.4-nano's
# April 1, 2027 removal is unchanged.
#
# THE EGRESS BLOCK HOLDS AND IS NOW THE WIDEST IT HAS BEEN: platform.openai.com,
# developers.openai.com and plain openai.com all still fail to resolve, and this
# audit additionally confirmed that every third-party aggregator it tried
# (openrouter.ai, models.litellm.ai, artificialanalysis.ai, nhimg.org) and even
# en.wikipedia.org fail to resolve too. So this catalog is carried entirely on
# search-result corroboration of OpenAI's own changelog, pricing and
# deprecations pages, with no first-party page read directly. Anthropic's
# platform.claude.com remains the ONLY provider documentation readable from this
# environment, which is why the Anthropic catalog in this package is verified to
# a standard this one and the Google one are not.
#
# THE NOVEMBER 23, 2026 AUDIT ADDED GPT-6.2 — ASTRA AND SOL, generally
# available November 17, 2026 — which makes every "there is still no GPT-6.2"
# line above history. See the superseded marker in the November 9 block for why
# those paragraphs are kept rather than deleted; the short version is that the
# quota-screenshot NAME was real while the reseller's $60 PRICE was wrong by
# 7.5x, so the rule that a name is not an add trigger survives intact.
# GPT-6.2 Astra takes the capability ceiling from GPT-6 Astra and is cheaper on
# every column, which is the first time a top-tier OpenAI release in this file
# has been; GPT-6.2 Sol takes the recommended-default slot from GPT-6.1 Sol at
# identical rates. Still no Terra and no Luna in the 6.2 line, so `gpt-6.2-terra`
# and `gpt-6.2-luna` 404, and GPT-6 Luna remains the cheap tier.
#
# THE NOVEMBER 21 FLOOR PASSED WITH NO PRICE CHANGE, which is the audit result
# worth carrying forward: gpt-5.6-sol is still $4/$20/$0.40, re-checked at this
# audit. The previous audits said in advance that the hints must not move on the
# calendar alone, and that is exactly what happened — doubling them to $5/$30 on
# the date would now over-bill the model by 25% input / 50% output. The
# previously single-sourced NOVEMBER 30, 2026 end date is now carried by several
# independent trackers as the date on OpenAI's pricing page, so it replaces
# November 21 as the live date to re-check, on the same observed-rate rule.
# NO OTHER PRICE MOVED on any entry in the week to November 23. gpt-4.1 and
# gpt-4.1-mini still leave the API on January 14, 2027.
#
# ONE DEFECT THIS AUDIT FIXED, and it is a whole-package one rather than an
# OpenAI one: the hand-written `max_value` maps beside each catalog have
# `default`s that match no model, and nothing failed when a newly added model
# was missing from one. Both 6.2 entries were first written without a
# `max_completion_tokens` key and silently inherited the 100000 default against
# their real 128000. Every provider's test module now derives the required keys
# from its own catalog. See the note on that map below.
#
# ONE WATCH ITEM FOR THE NEXT AUDIT: whether OpenAI publishes a post-promotional
# rate for gpt-5.6-sol on or after November 30, 2026, and whether an Ultrafast
# service tier appears for either GPT-6.2 model — GPT-6 Astra and GPT-6.1 Sol
# both have one and the 6.2 pair does not, which is currently the only reason
# either older entry is worth staying on.
#
# THE NOVEMBER 30, 2026 AUDIT RAN THE FIRST HALF OF THAT WATCH ITEM on the date
# itself and the answer was NO CHANGE: gpt-5.6-sol is still reported at $4/$20
# with cached input at $0.40, so its hints were left alone, and the reported
# successor rate ($5/$30/$0.50, still from the single customer email rather than
# an observed page) is recorded in that entry's description as what to watch for.
# The Ultrafast half is also still open: no Ultrafast tier has appeared for
# either GPT-6.2 model. What the November 30 audit DID change is in google.py,
# not here — the Gemini 4 Argon and Carbon December 1 step-up — and no OpenAI
# rate moved in the week to November 30, 2026. GPT-6.2 Astra and Sol (November
# 17, 2026) remain the newest OpenAI models; the only OpenAI release in the week
# was a chat-tuned GPT-6.2 reaching ChatGPT's Chat tab on November 23, which is
# a product surface and not an API model id, so nothing was added.
#
# THE DECEMBER 7, 2026 AUDIT CLOSED THAT WATCH ITEM: gpt-5.6-sol's promotion is
# OVER AND THE HINTS MOVED. Two first-party pages were quoted back in search
# results on this date and they agree: OpenAI's own model page for the id
# (`developers.openai.com/api/docs/models/gpt-5.6-sol`) shows $5/$30, and the
# ChatGPT Work/Codex token rate card on help.openai.com — re-dated to this
# audit's date — lists it at $5.00 input / $0.50 cached / $30.00 output. That is
# an OBSERVED PUBLISHED RATE, which is the only trigger the rule above accepts,
# and it matches the $5/$30/$0.50 successor figure the November 23 and 30 audits
# recorded from a single customer email. So all three hints were raised
# together, exactly as those audits said to. The rule held up in both
# directions: the calendar alone (November 21, then November 30) was correctly
# refused twice, and the rate was raised the first time a page actually showed
# it rather than on the fourth re-check of a date.
#   * ONE STALE MIRROR TO IGNORE: help-lb.openai.com still serves $4/$0.40/$20
#     for this id. It is a load-balancer copy of the same help article, it also
#     omits GPT-6.2 Astra and the whole Terra/Luna tier, and the canonical
#     help.openai.com article disagrees with it — so it is a stale cache, not a
#     second live rate. Recorded because a future audit searching this id WILL
#     be handed both numbers.
#   * WHAT THIS BREAKS ELSEWHERE IN THE FILE, and it is the reason this is not a
#     three-line change: gpt-5.5's entry said it "costs more than GPT-5.6 Sol"
#     at $5/$30 against $4/$20. The two are now IDENTICALLY priced, so that
#     sentence is false and has been rewritten. Any other cross-entry price
#     comparison naming $4/$20 for this id is likewise stale.
#   * WHAT IT DOES NOT CHANGE: gpt-6-sol ($2/$10) still undercuts this id on
#     both columns, by more than before, so both GPT-5.6 entries stay legacy and
#     `test_each_undercuts_the_gpt56_tier_it_succeeds` still passes. The 0.1x
#     cache-read and 1.25x cache-write ratios the GPT-5.6 tier is tested on hold
#     at the new rate ($0.50 and $6.25), so no test expectation was loosened to
#     fit this change.
#
# NO OTHER OPENAI RATE MOVED in the week to December 7, 2026, and NO MODEL WAS
# ADDED OR REMOVED. GPT-6.2 Astra and Sol (November 17, 2026) are still the
# newest OpenAI models and GPT-6.2 Astra still the ceiling; the week's two
# OpenAI catalog events are both deliberately absent for reasons this file
# already applies to their tiers:
#   * GPT-6.2 CYBER, announced December 2, 2026 with early access for eligible
#     customers. It is the third member of the Daybreak-gated cyber tier
#     documented at the top of this file, so it is absent for the same reason
#     gpt-5.6-cyber and gpt-6-cyber are: no self-serve route, and it would 404
#     for every key this catalog serves. No published rate was found for it.
#   * HEALTHCARE CONFIGURATIONS of GPT-6.2 Astra, GPT-6.2 Sol, GPT-6 Astra and
#     GPT-6.1 Sol, added to the API on November 24, 2026. These are
#     configurations of ids already catalogued here, not new ids, so there is
#     nothing to add.
# The Ultrafast half of the November 23 watch item is STILL OPEN: no Ultrafast
# service tier has appeared for either GPT-6.2 model.
#
# ONE CHATGPT-ONLY RETIREMENT, RECORDED SO IT IS NOT READ AS AN API DATE:
# OpenAI announced on November 23, 2026 that on DECEMBER 23, 2026 it retires
# GPT-5.6 Sol from ChatGPT's Chat tab and GPT-5.6 Sol AND Terra from ChatGPT
# Work and Codex. The notice names Chat, Work and Codex and nothing else, the
# API deprecations page still lists NO date for any GPT-5.6 id, and OpenAI's
# reply on the announcement says Sol stays reachable afterwards through Daybreak
# Blue while GPT-5.6 Luna stays in Work and Codex. This is the same
# product-surface-vs-API split as gpt-5.5's October 14, 2026 ChatGPT retirement
# and gpt-4.1's February 13, 2026 one: BOTH GPT-5.6 ENTRIES STAY, and a future
# audit must not delete them over December 23. One third-party write-up does
# claim API integrations are cut off that night and names `gpt-6.1-sol` as the
# migration target; it contradicts the official notice and uses pre-6.2 naming,
# so it was not acted on.
#
# THE DECEMBER 11, 2026 AUDIT ADDED GPT-6.3 ASTRA, generally available THE SAME
# DAY the audit ran — the shortest gap between a release and its appearance here
# so far, and the case this file's cadence exists for. It is the new capability
# ceiling and is catalogued first. Four things about it that the file's existing
# habits would get wrong:
#   * THE PRICE DID NOT MOVE. $8/$40 with $0.40 cached input are EXACTLY GPT-6.2
#     Astra's numbers on every column. The 6.2 release had made "a new flagship
#     undercuts the one it supersedes" look like the pattern; this one matched
#     instead, so there is no direction to assume and
#     `test_astra_undercuts_the_astra_it_supersedes_on_every_column` must NOT be
#     generalised to the 6.3 pair — the 6.3 test asserts equality on purpose.
#   * ASTRA ONLY. No GPT-6.3 Sol (OpenAI's release FAQ says so outright), Terra
#     or Luna. That is three consecutive releases that skipped Luna and two that
#     skipped Terra, so `gpt-6.2-sol`, `gpt-6.1-terra` and `gpt-6-luna` remain
#     the current Sol, Terra and cheap tiers and their entries now say so.
#   * TWO CAPABILITIES `ModelConfig` CANNOT HOLD, both recorded in the entry's
#     description instead: native AUDIO AND VIDEO input (Responses and Agents
#     APIs; audio input bills at the same $8 per 1M as text, output stays text),
#     and PERSISTENT REASONING, for which OpenAI's model page says to OMIT
#     reasoning effort rather than pass a level. The schema has no audio
#     modality flag and `_REASONING_EFFORT_OPTIONS` is a list of values the
#     client sends one of, so neither can be expressed as a field; a `persistent`
#     effort option would put an undocumented value behind a dropdown. See the
#     comments on `_GPT63_MODELS` and its effort entry.
#   * NO DEPRECATION came with it. GPT-6.2 Astra, both 6.1 models and the whole
#     GPT-6 tier keep no shutdown date, so 6.2 Astra was marked legacy, not
#     removed.
#
# THE EGRESS BLOCK IS WORSE THAN AT ANY PREVIOUS AUDIT and it matters most on the
# one entry added fresh: platform, developers, help and plain openai.com all
# fail to resolve, and so does openrouter.ai, so this audit could read NO
# first-party or aggregator page for GPT-6.3 Astra and worked entirely from
# search results, several of which quote OpenAI's own model page back verbatim.
# The id, the December 11 date, the $8/$0.40/$40 base rates, the 922K input
# ceiling, the 128K output cap, the effort scale and the persistent-mode
# instruction are each corroborated across many independent same-day sources
# that agree exactly. THREE FIGURES ARE NOT at that standard and are flagged in
# the entry: the $10 cache write (the family's 1.25x rule, two aggregators), the
# $4/$20 batch rate (the 50% rule, no first-party read), and the 272K
# long-context threshold — most write-ups did not confirm that tier for this id,
# one gave $16/$0.80/$60 outright, and one called it speculation. It is carried
# because those are the family-wide 2x/1.5x multipliers on this model's base
# rates rather than new numbers, and because leaving the id out of
# `_LONG_CONTEXT_SURCHARGE_MODELS` would under-bill a long request by half on
# input. Re-check all three at the first audit that can reach openai.com.
#
# NO OTHER OPENAI RATE MOVED in the week to December 11, 2026 and nothing was
# removed. ONE NEW SHUTDOWN LANDED AND IT TOUCHES NOTHING HERE, recorded so a
# later audit does not go looking: gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, o3
# and o3-pro left the API on DECEMBER 11, 2026 — the audit's own date — under a
# notice dated June 11, 2026, with gpt-6.2-sol as the replacement. None of the
# six is or ever was catalogued here, so there was nothing to delete. The two
# dates this file does carry are unchanged and both still ahead: gpt-4.1 and
# gpt-4.1-mini on January 14, 2027, and gpt-5.4-nano on April 1, 2027. The
# Ultrafast half of the November 23 watch item is STILL OPEN and now covers
# three models: no Ultrafast tier for either GPT-6.2 model or for GPT-6.3 Astra.
#
# ONE WATCH ITEM FOR THE NEXT AUDIT: whether OpenAI publishes `persistent` as a
# real `reasoning.effort` value, or documents the mode as a separate parameter.
# If it becomes a value, add it to the `_GPT63_MODELS` effort list and say so
# there; if it stays "omit the parameter", leave the list alone — the client
# cannot send an absence through an options list, and the entry's description is
# the right place for it.

# DECEMBER 20, 2026 AUDIT: NOTHING CHANGED IN THIS FILE. No price moved, no
# model was added and none was removed. GPT-6.3 Astra (December 11, 2026) is
# still OpenAI's newest and most capable model, nine days on, and still the
# capability ceiling here; `gpt-6.2-sol` is still the current Sol tier and the
# recommended default, since the 6.3 release covered Astra alone. There is still
# no GPT-6.3 Sol, Terra or Luna, and no GPT-7 has been announced.
#
# THE NEGATIVE IS RECORDED BECAUSE A MODEL DID LAND THIS WEEK — IN google.py.
# Gemini Helium (December 18, 2026) was added there as the successor to Gemini 4
# Hydrogen. That is the second consecutive week in which exactly one of the three
# providers shipped, and the direction flipped: on December 11 it was this file
# that gained an entry while the other two held still. An audit that assumes the
# three catalogs move together will invent an entry here; they do not.
#
# ONE NON-EVENT WORTH NAMING so a later audit does not go looking for it as a
# missing model: `gpt-live-1.2`, a realtime session model with video over WebRTC,
# appears in OpenAI's API changelog this month and is DELIBERATELY ABSENT, for
# the reason google.py gives for the Gemini Live pair and the Transcribe pair —
# a realtime speech model is priced on separate per-modality audio and text
# rates, where `ModelConfig` carries one input/output pair, so any entry would
# misprice at least one modality. It is also not reached through `chat()`.
#
# THE TWO DATES THIS FILE CARRIES ARE UNCHANGED AND BOTH STILL AHEAD: gpt-4.1
# and gpt-4.1-mini leave the API on January 14, 2027 (25 days out), and
# gpt-5.4-nano on April 1, 2027. No new OpenAI shutdown notice landed in the
# week to December 20. The Ultrafast watch item from November 23 is STILL OPEN
# and still covers three models: no Ultrafast tier for either GPT-6.2 model or
# for GPT-6.3 Astra. The `persistent` watch item below is also still open — no
# source this week says whether OpenAI has made it a real `reasoning.effort`
# value or kept it as "omit the parameter".
#
# SOURCING, DECEMBER 20, 2026: unchanged and at its worst. Every openai.com host
# (platform, developers, help, and plain openai.com) still fails to resolve from
# this environment, and BOTH aggregator fallbacks are now gone — openrouter.ai
# since December 11 and artificialanalysis.ai as of this audit — so there is no
# path from here to a first-party or aggregator read of OpenAI's pricing or
# model pages. Every figure in this file remains search-result corroboration.
# anthropic.py was read first-party again on this date, for the tenth audit
# running, so the asymmetry that file's note describes holds unchanged.

# DECEMBER 21, 2026 AUDIT: NOTHING CHANGED IN THIS FILE. No price moved, no
# model was added and none was removed. GPT-6.3 Astra (December 11, 2026) is
# still OpenAI's newest and most capable model, ten days on, and still the
# capability ceiling here; `gpt-6.2-sol` is still the current Sol tier and the
# recommended default. There is still NO GPT-6.3 Sol, Terra or Luna — the 6.3
# release covered Astra alone and has not been extended down the tiers in the
# ten days since — and no GPT-7 has been announced.
#
# TWO NON-EVENTS FROM THIS WEEK, both recorded by name so a later audit does not
# go looking for a missing model or mistake either for a deprecation:
#   * `gpt-live-1.2` NOW HAS A PUBLISHED RATE CARD and is still deliberately
#     absent — the rate card is itself the reason. It bills PER MINUTE, reported
#     at $0.07/min for active audio-plus-video, $0.05/min audio and $0.02/min
#     standby, replacing gpt-live-1.1. `ModelConfig` carries one per-token
#     input/output pair and has no minute dimension at all, so an entry could
#     not express this pricing even approximately, let alone the three-way split
#     by session state. The December 20 note called it absent for being a
#     realtime speech model not reached through `chat()`; both reasons hold and
#     the pricing one is the stronger.
#   * SELF-SERVE FINE-TUNING JOB SUBMISSION STOPPED ON DECEMBER 15, 2026. No
#     model id leaves the API because of it and nothing in this catalog is a
#     fine-tune, so it is not a catalog event — but it is being written up in
#     places as an OpenAI "deprecation", and an audit that reads one of those
#     summaries could go hunting for an entry to remove. There is none.
#
# THE TWO DATES THIS FILE CARRIES ARE UNCHANGED AND BOTH STILL AHEAD: gpt-4.1
# and gpt-4.1-mini leave the API on January 14, 2027 (24 days out) and
# gpt-5.4-nano on April 1, 2027. No new OpenAI shutdown notice landed in the day
# to December 21.
#
# ONE DATE TWO DAYS OUT THAT IS NOT AN API DATE, flagged because the NEXT AUDIT
# WILL RUN AFTER IT AND WILL MEET THE COVERAGE: gpt-5.6-sol leaves ChatGPT's
# Chat tab, ChatGPT Work and Codex on DECEMBER 23, 2026. Its entry below already
# spells out why that is not a reason to delete it — the deprecations page lists
# no shutdown date for any GPT-5.6 id and OpenAI's own reply on the announcement
# says the model stays reachable afterwards — and this is the same
# product-surface-versus-API split as gpt-5.5's October 14, 2026 ChatGPT
# retirement. Expect write-ups dated December 23-24 calling it "retired". It is
# not retired from the API, and the trigger to remove the entry remains a dated
# notice on the deprecations page.
#
# BOTH WATCH ITEMS ARE STILL OPEN. No Ultrafast tier for either GPT-6.2 model or
# for GPT-6.3 Astra (open since November 23), and no source this week says
# whether `persistent` has become a real `reasoning.effort` value or is still
# "omit the parameter".
#
# SOURCING, DECEMBER 21, 2026: unchanged and still at its worst. Every
# openai.com host (platform, developers, help, and plain openai.com) fails to
# resolve from this environment, and both aggregator fallbacks remain gone
# (openrouter.ai since December 11, artificialanalysis.ai since December 20), so
# there is no path from here to a first-party or aggregator read of OpenAI's
# pricing or model pages. Every figure in this file is search-result
# corroboration. anthropic.py was read first-party again on this date, for the
# eleventh audit running, so the asymmetry that file's note describes holds.

_GPT41_MODELS = {"gpt-4.1", "gpt-4.1-mini"}

# OpenAI applies a request-wide surcharge once a 1.05M-context GPT-5 model's
# input exceeds this threshold. Finance imports these constants so the request
# pricing rule stays beside the model catalog rather than becoming a second,
# drifting model list.
LONG_CONTEXT_PRICING_THRESHOLD = 272_000
LONG_CONTEXT_INPUT_MULTIPLIER = 2.0
LONG_CONTEXT_OUTPUT_MULTIPLIER = 1.5
_LONG_CONTEXT_SURCHARGE_MODELS = {
    "gpt-5.6",
    *_GPT56_MODELS,
    *_GPT55_STANDARD_MODELS,
    *_GPT_PRO_MODELS,
    "gpt-5.4",
    # The whole GPT-6 family carries the same 2x input / 1.5x output multipliers
    # as the GPT-5 models past 272K input: Astra bills $20 / $2 / $75 and Sol
    # $4 / $15 over the line. It applies to the FULL request, not the overage.
    *_GPT6_ALL,
}

# Models that don't support temperature parameter
_NO_TEMPERATURE_MODELS = _REASONING_MODELS | _REASONING_TIER_MODELS

# Prefixes that identify a reasoning model this catalog has not seen yet — a
# dated snapshot (`gpt-6-astra-2026-09-03`) or a family member released after
# this file was written. The capability helpers below fall back to these so an
# unknown reasoning model gets `max_completion_tokens` and no `temperature`
# rather than the standard-chat-model defaults, which would 400. One tuple,
# because it was spelled out at four call sites and the "gpt-6" entry would
# otherwise have had to be added to each of them.
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")

# Request parameters a model rejects outright, beyond the temperature gate
# above. These are PASSTHROUGH kwargs — the client copies them onto the request
# whenever a caller supplies one — so a model that 400s on them needs the drop
# to happen here rather than at each call site. The GPT-6 family — Astra, Sol,
# Luna, the 6.1 pair and the 6.2/6.3 Astras alike — removed the
# sampling/logprob controls and
# replaced `prompt_cache_retention` with `prompt_cache_options.ttl`.
#
# Sol and Luna document the sampling drops as conditional ("remove temperature,
# top_p and top_logprobs when effort is not none"), but they are listed here
# unconditionally on purpose: this catalog cannot see the effort a given request
# will carry, every call site here runs at the medium default rather than
# `none`, and providers already return a flat 400 on temperature for both
# (reported against Bedrock's Converse path). Dropping a parameter that would
# have been accepted at effort=none costs nothing; sending one that is rejected
# fails the request.
_UNSUPPORTED_REQUEST_PARAMS: Dict[str, frozenset[str]] = {
    model: frozenset(
        {"logprobs", "prompt_cache_retention", "temperature", "top_logprobs", "top_p"}
    )
    for model in _GPT6_ALL
}


# DECEMBER 28, 2026 AUDIT: NOTHING CHANGED IN THIS FILE. No price moved, no
# context window or output cap moved, no parameter map changed, and no model
# was added or removed. gpt-6.3-astra (December 11, 2026) is still OpenAI's
# newest and most capable model at $8/$40 with $0.40 cached input, re-confirmed
# across independent write-ups this run, so the capability-ceiling claim in its
# entry is still true seventeen days on and the "newest" wording needs no edit.
#
# TWO MODELS SHIPPED IN THE WINDOW AND NEITHER IS CATALOGUABLE, which is the
# whole substance of this audit. OpenAI released both on DECEMBER 21, 2026 —
# the same day Anthropic shipped Opus 5.6 and Sonnet 5.6, which is why the
# week's coverage is dense — and the reason each is excluded is ACCESS, not
# recency, so a later audit must not read "released a week ago" as "add it
# next time". Neither is reachable with an ordinary API key, and this file
# catalogues only what an ordinary key can call:
#
#   * GPT-6.2 CYBER went GA for approved organizations on December 21, 2026.
#     This id was already tracked here as announced on December 2, 2026 with
#     early access (see the note above), so December 21 moved it from early
#     access to GA for the SAME gated population rather than opening it up:
#     access still needs Daybreak Red membership and OpenAI's security
#     approval, and the changelog entry describes it as investigating
#     vulnerabilities in code and binaries and verifying patches through the
#     Responses API. It is the same exclusion ground as anthropic.py's Mythos
#     twins — a verification-gated sibling of a catalogued tier — and the same
#     answer: stay out until an ordinary key can call it.
#
#   * GPT-ADA is NEW TO THIS FILE and is the first model of OpenAI's "Voyager"
#     programme, announced December 21, 2026. It is restricted to Voyager
#     partners, has no published rate card and no model-page specs, so there is
#     nothing to catalogue even if access were open. Recorded here by name so
#     the next audit recognises it as already-assessed rather than a missed
#     release; re-check it only if OpenAI publishes general availability and a
#     price. Note the name breaks the family pattern entirely — no Astra / Sol
#     / Terra / Luna tier word and no version number — so it is not a variant
#     of anything below.
#
# ONE MORE RELEASE, ALSO NOT OURS: gpt-live-1.2 (December 18, 2026) adds video
# and ten voices to the Live API. That is the realtime/streaming-voice surface,
# not the chat-completions text catalogue this file serves, and no entry here
# has ever carried a Live id.
#
# THE DECEMBER 23, 2026 CHATGPT RETIREMENT HAS NOW PASSED AND CHANGED NOTHING
# HERE, exactly as the three audits before it said it would. OpenAI's November
# 23, 2026 notice removed GPT-5.6 Sol from ChatGPT's Chat tab and GPT-5.6 Sol
# and Terra from ChatGPT Work and Codex on that date. The date is five days
# gone, both entries below stay, and the API deprecations page still lists NO
# shutdown date for ANY GPT-5.6 id. DO NOT DELETE EITHER ENTRY OVER THIS — a
# product-surface retirement is not an API retirement, the same split as
# gpt-5.5's October 14, 2026 ChatGPT removal, and that id is still callable
# today. An audit tempted to prune the GPT-5.6 tier now that the date has
# passed would break pinned workloads that still resolve.
#
# THE NEXT REAL API DATE IN THIS FILE IS JANUARY 14, 2027, seventeen days out,
# when gpt-4.1 and gpt-4.1-mini are removed from the API under the October 14,
# 2026 GPT-4 series notice (replacement gpt-6-luna). Both entries already carry
# the date and are marked DEPRECATED; the audit that runs after it should
# delete them and clear them from `_GPT41_MODELS` and every parameter map.
# gpt-5.4-nano follows on April 1, 2027 and gpt-5.4 on April 14, 2027.
#
# SOURCING, DECEMBER 28, 2026: unchanged and still at its worst. Every
# openai.com host — platform.openai.com, developers.openai.com and plain
# openai.com — fails DNS resolution from this environment, re-confirmed this
# run, and both aggregator fallbacks earlier audits used (openrouter.ai,
# artificialanalysis.ai) remain unresolvable too. So NOT ONE FIGURE IN THIS
# FILE WAS READ OFF AN OPENAI PAGE THIS RUN; every number is multi-source
# search corroboration of OpenAI's pricing and changelog as quoted by third
# parties. anthropic.py was read first-party again on this date, so the
# three-way asymmetry holds and a cross-provider comparison drawn from all
# three files must not be presented as equally evidenced.

OPENAI_MODELS: Dict[str, ModelConfig] = {
    # Ordered newest-release-first. Unlike the Anthropic catalog, order here is
    # presentational only: every lookup goes through `_matches_model_family`,
    # which matches the id exactly or as a dated snapshot (`-20…`) and never as a
    # substring, so "gpt-6-sol" cannot capture "gpt-6.1-sol".
    #
    # THE CURRENT FLAGSHIP TIER, in release order: GPT-6.3 Astra (generally
    # available December 11, 2026) holds the capability ceiling, and the GPT-6.2
    # pair below it (November 17, 2026) are Astra's immediate predecessor and
    # `gpt-6.2-sol`, which is STILL the current Sol tier and the recommended
    # default — the 6.3 release covered Astra alone, so Sol was not superseded.
    # GPT-6.3 Astra took the ceiling from GPT-6.2 Astra at the IDENTICAL price;
    # GPT-6.2 Astra had taken it from GPT-6 Astra at a LOWER one. The two
    # releases therefore point opposite ways on price and neither direction is a
    # rule to carry into the next one.
    #
    # EVIDENCE STANDARD, stated once for all three entries because it is weaker
    # than this file's Anthropic counterpart and must not be read as equal:
    # every figure in them is multi-source search corroboration of OpenAI's
    # pricing and model pages, NOT a first-party read. Every openai.com host
    # (including platform.openai.com and developers.openai.com) is still
    # refused from this environment — re-confirmed December 11, 2026, and
    # openrouter.ai, the aggregator fallback earlier audits used, now fails to
    # resolve too — so the egress note above applies in full. The base rates,
    # cached-input rates, context window and max output below were consistent
    # across five or more independent write-ups; the figures that were NOT are
    # called out where they appear, two on GPT-6.2 Astra and three on GPT-6.3
    # Astra.
    "gpt-6.3-astra": ModelConfig(
        model_identifier="gpt-6.3-astra",
        name="gpt-6.3-astra",
        description="OpenAI's newest and most capable model (generally available December 11, 2026, in the API alongside ChatGPT and Codex) and the new capability ceiling of this catalog, for the hardest coding, reasoning and long-horizon agentic work. THE PRICE DID NOT MOVE, which is the first thing to get right about it: $8/$40 per 1M input/output tokens with cached input at $0.40 are EXACTLY GPT-6.2 Astra's numbers on every column, so a costing model built on that entry carries over unchanged and the gain is capability only. That makes it the opposite trap to the 6.2 release, where the newer flagship was cheaper than the model it superseded — an audit that assumes either direction as a rule writes the wrong hints. Cached input is 5% of input, the rate GPT-6.1 Sol introduced and both later tiers kept. Past 272K input tokens the whole request bills at 2x input and cache / 1.5x output ($16/$60), the same family-wide surcharge as every other GPT-6 model. 1.05M context window (922K of it input), 128K max output. TWO GENUINELY NEW CAPABILITIES, neither of which this ModelConfig can express, so they are recorded here instead. First, NATIVE AUDIO AND VIDEO INPUT through the Responses and Agents APIs — audio input bills at the same $8 per 1M as text and image, and output stays text-only, so there is no separate audio-output rate to carry; `support_images`/`support_files` are the only modality flags this schema has and neither of them says \"audio\", so a caller sizing an audio request must read this description rather than the flags. Second, PERSISTENT REASONING (\"persistent mode\", up to 24 hours, Codex and the Responses API): OpenAI's model page says to OMIT reasoning effort when using it rather than pass a level, which is why it is NOT offered as an effort option below — `reasoning_effort_levels` returns values the client sends one of, and it cannot express \"send nothing\". A caller that wants persistent mode must drop the parameter at the call site. Otherwise the EFFORT SCALE is GPT-6.2 Astra's, confirmed on OpenAI's own model page: low, medium, high, xhigh, max, with `none`/`minimal` a 400 — so there is no effort level at which Chat Completions will call function tools, and tool calling here is Responses-only. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. `reasoning.mode: \"pro\"` is NOT documented for this tier and is therefore not offered here. `service_tier` fast runs at $16/$80 and batch at $4/$20, both the usual multiples. THERE IS NO GPT-6.3 SOL, TERRA OR LUNA — OpenAI's release FAQ says so for Sol outright, and no source names the other two — so `gpt-6.2-sol` stays the Sol tier and `gpt-6-luna` the cheap tier. OpenAI has announced NO deprecation for GPT-6.2 Astra or any other GPT-6 id alongside this release, so the older tiers are superseded rather than expiring; do not read this entry as putting any of them on a clock. EVIDENCE QUALITY, STATED BECAUSE IT IS WEAKER HERE THAN ANYWHERE ELSE IN THIS FILE: every openai.com host — platform, developers, help — plus openrouter.ai is refused by this environment's egress policy, so no audit run from here can read OpenAI's pricing page or model page directly. The id, the December 11 date, the $8/$0.40/$40 rates, the 922K input ceiling and the 128K output cap are corroborated across many independent same-day write-ups and aggregators that agree exactly; the effort scale and the persistent-mode instruction are quoted from OpenAI's own model page via search excerpts rather than read. THREE FIGURES ARE WEAKER STILL and are flagged so a later audit does not read them as settled: the $10 cache-write rate (the 1.25x input the whole family charges, and reported by two aggregators), the $4/$20 batch rate (the 50% rule, not a first-party read), and the 272K long-context threshold — most write-ups did NOT confirm that tier for this id, one stated the $16/$0.80/$60 figures outright, and one explicitly called it speculation that 6.3 retains 6.2's cliff. It is carried because those figures are exactly the family-wide 2x/1.5x multipliers applied to this model's base rates, i.e. the rule rather than a new number; re-check it from the pricing page at the first audit that can reach openai.com.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=8.0,
        output_cost_hint=40.0,
        cache_read_cost_hint=0.40,  # 5% of input — the GPT-6.1/6.2/6.3 rate
        cache_write_cost_hint=10.0,  # Cache writes: 1.25x input (30-min TTL)
    ),
    "gpt-6.2-astra": ModelConfig(
        model_identifier="gpt-6.2-astra",
        name="gpt-6.2-astra",
        description="Legacy — succeeded by GPT-6.3 Astra (December 11, 2026) at the IDENTICAL $8/$40 per 1M input/output tokens with the same $0.40 cached input, so there is no cost argument for staying and this is kept for pinned workloads only. OpenAI has published no shutdown date for this id, so nothing expires. THERE IS NO CAPABILITY ARGUMENT EITHER, and that is worth stating because most legacy entries in this file do have one: the parameter contract, effort scale, context window and output cap are all unchanged on 6.3, so the swap is an id change and a capability gain with nothing traded away. The only reasons to stay here are a pinned workload or a prompt tuned to this model. Generally available November 17, 2026, in the API alongside ChatGPT Work and Codex; it held the capability ceiling for 24 days. It superseded GPT-6 Astra and was CHEAPER ON EVERY COLUMN, which is unusual for a top-tier release: $8/$40 against $10/$50 (20% off), and cached input $0.40 against $1.00 — a 60% cut, because GPT-6.2 reads cached input at 5% of the input rate where the GPT-6 tier read at 10%. That 5% rate is the one GPT-6.1 Sol introduced and it now covers the 6.1, 6.2 and 6.3 tiers alike. NOTE THE TWO RELEASES PULL IN OPPOSITE DIRECTIONS ON PRICE — 6.2 undercut its predecessor, 6.3 matched this entry exactly — so neither \"newer is cheaper\" nor \"newer is dearer\" is a rule to apply to the next one. Past 272K input tokens the whole request bills at 2x input and cache / 1.5x output ($16/$60), the same family-wide surcharge as every other GPT-6 model. 1.05M context window (922K of it input), 128K max output, text and image input (plus PDF through the Responses API `file` input), structured outputs, prompt caching. It has NO audio or video input and no persistent reasoning mode — both arrived with 6.3 — so those are the capability reasons to move. Batch is $4/$20 and `-fast` runs at $16/$80, both the usual multiples. SAME PARAMETER CONTRACT AS THE REST OF GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. The EFFORT SCALE is GPT-6 Astra's, not GPT-6.1 Terra's: effort runs low through max and defaults to medium, and `none`/`minimal` return a 400 — so there is no effort level at which Chat Completions will call function tools, and tool calling here is Responses-only. GPT-6.3 Astra keeps this scale exactly. `reasoning.mode: \"pro\"` is NOT documented for this tier and is therefore not offered here. TWO FIGURES BELOW ARE SINGLE-SOURCED, flagged so a later audit does not read them as settled: the $10 cache-write rate (one write-up, though it is exactly the 1.25x input the whole GPT-6 family charges, which is why it is carried), and the long-context cached-input rate, which follows the 2x rule rather than being published. OpenAI has announced NO deprecation for GPT-6 Astra, GPT-6.1 Sol, GPT-6.1 Terra or this id alongside the 6.3 release, so the older tiers are superseded rather than expiring — do not read the entry above as putting any of them on a clock.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=8.0,
        output_cost_hint=40.0,
        cache_read_cost_hint=0.40,  # 5% of input — the GPT-6.2 rate, not GPT-6's 10%
        cache_write_cost_hint=10.0,  # Cache writes: 1.25x input (single-sourced)
    ),
    "gpt-6.2-sol": ModelConfig(
        model_identifier="gpt-6.2-sol",
        name="gpt-6.2-sol",
        description="The recommended default for most workloads (generally available November 17, 2026 alongside GPT-6.2 Astra): the cost-efficient high-end tier for agentic coding, computer use and professional work, succeeding GPT-6.1 Sol. IT IS STILL THE CURRENT SOL TIER — the December 11, 2026 GPT-6.3 release covered Astra only, and OpenAI's release FAQ says outright that there is no GPT-6.3 Sol, so `gpt-6.3-sol` 404s and nothing supersedes this entry. The migration from 6.1 was an ID SWAP AND NOTHING ELSE on price: $2/$10 per 1M input/output tokens with cached input at $0.10 and cache writes at $2.50 are exactly GPT-6.1 Sol's numbers, so a costing model built on that entry carries over unchanged — the gain is capability, not rate. Reserve GPT-6.3 Astra for when this model at high effort falls short, and note Astra is still only 4x this model's input price rather than the 5x GPT-6 Astra was, because 6.3 held 6.2's $8/$40. Past 272K input tokens the whole request bills at 2x input and cache / 1.5x output ($4/$15). 1.05M context window (922K of it input), 128K max output, text and image input (plus PDF through the Responses API `file` input), structured outputs, prompt caching. Batch is $1/$5 and `-fast` runs at $4/$20. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. EFFORT runs low through max and defaults to medium; `none`/`minimal` return a 400, as on GPT-6.1 Sol and Astra, so tool calling is Responses-only here too — GPT-6.1 Terra and GPT-6 Sol/Luna remain the only models in this catalog that can call function tools over Chat Completions. `reasoning.mode: \"pro\"` is NOT documented for this tier. No Ultrafast service tier has been announced for either 6.2 model or for GPT-6.3 Astra; GPT-6.1 Sol's `service_tier: \"ultrafast\"` at $12/$60 is documented on that id, not this one, so do not assume it carries over. The audio/video input and persistent reasoning mode that arrived with GPT-6.3 Astra are on that id only and have NOT been given to this one. OpenAI has published no deprecation for GPT-6.1 Sol, so that entry stays callable and is kept below for pinned workloads.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        cache_read_cost_hint=0.10,  # 5% of input, same as GPT-6.1 Sol
        cache_write_cost_hint=2.5,  # Cache writes: 1.25x input
    ),
    # GPT-6.1 Terra — generally available October 26, 2026. The cost-efficiency
    # pick, and the first mid tier since GPT-5.6 Terra. NOT OpenAI's newest
    # model since GPT-6.2 shipped on November 17, 2026, and never its most
    # capable: GPT-6.2 Astra above is the ceiling and both Sol tiers outrank it.
    #
    # ON `support_files`, because the model page looks like it contradicts it:
    # OpenAI lists this model's input modalities as text and image only, with
    # no file or PDF modality — and lists exactly that same pair for GPT-6
    # Astra and GPT-6.1 Sol, both of which have carried `support_files=True`
    # here since they were added, because PDF reaches these models as a
    # Responses-API `file` input rather than as a listed modality. So "text,
    # image" on the page is NOT grounds to flip this flag for Terra alone:
    # whether it is right is a family-wide question, and splitting Terra off
    # from Astra and Sol on it would be a divergence rather than a correction.
    # `test_input_modality_flags_match_the_rest_of_gpt6` pins Terra to its
    # siblings so that cannot happen silently.
    "gpt-6.1-terra": ModelConfig(
        model_identifier="gpt-6.1-terra",
        name="gpt-6.1-terra",
        description="The cost-efficiency pick of the catalog (generally available October 26, 2026): the first Terra-class release since GPT-5.6, aimed at fast computer use, visual reasoning and everyday professional work. IT IS STILL THE CURRENT TERRA TIER — neither the GPT-6.2 release nor GPT-6.3 Astra covered Terra, so `gpt-6.2-terra` and `gpt-6.3-terra` both 404 and nothing supersedes this entry. It is NO LONGER OpenAI's newest model — GPT-6.2 Astra and GPT-6.2 Sol shipped November 17, 2026 and GPT-6.3 Astra on December 11, 2026 — and it was never the cheapest here either (GPT-6 Luna is, at $0.10/$0.50). OpenAI measures it 15 percentage points above GPT-5.6 Terra at medium effort for roughly a third of the cost, and Artificial Analysis puts its low and medium levels on the cost-efficiency frontier. It is NOT the capability ceiling: OpenAI recommends a Sol tier or Astra for the hardest coding, and independent benchmarks place Terra below both. $1/$5 per 1M input/output tokens — half or less of GPT-5.6 Terra's $2/$12 and half of GPT-6.2 Sol's $2/$10 — with cached input at $0.05 (5% of input, the rate GPT-6.1 introduced and GPT-6.2 kept; the GPT-6 tier reads at 10%) and cache writes at $1.25 for 30-minute retention, $2.50 for 12-hour. Past 272K input tokens the whole request bills at 2x input and cache / 1.5x output ($2/$7.50, cache reads $0.10). 1.05M context window (922K of it input), 128K max output, text and image input (plus PDF), text output, structured outputs, prompt caching. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. The EFFORT SCALE is the one place it parts from GPT-6.1 Sol, and it parts in the useful direction: all six levels — none, low, medium (the default), high, xhigh, max — where Sol and Astra both 400 on `none`. That makes this the only GPT-6.1 model whose function tools can be called over Chat Completions; above `none` tool calling is Responses-only, as elsewhere in the family. Scattered reports say effort `none` also re-admits temperature and top_p on this model; that is not documented by OpenAI, every call site here runs at the medium default, and `supports_temperature` is a single flag that cannot be made conditional on effort, so the sampling parameters stay dropped unconditionally. `reasoning.mode: \"pro\"` is NOT documented for the GPT-6.1 tier and is therefore not offered here. OpenAI has announced no deprecation for GPT-5.6 Terra alongside this release, so the older mid tier is superseded rather than expiring.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=1.0,
        output_cost_hint=5.0,
        cache_read_cost_hint=0.05,  # 5% of input — the GPT-6.1 rate, not GPT-6's 10%
        cache_write_cost_hint=1.25,  # Cache writes: 1.25x input (30-min TTL)
    ),
    # GPT-6.1 Sol — generally available September 29, 2026. Superseded as
    # OpenAI's newest model by GPT-6.1 Terra on October 26, 2026, but still the
    # stronger of the two; GPT-6 Astra below remains the ceiling.
    "gpt-6.1-sol": ModelConfig(
        model_identifier="gpt-6.1-sol",
        name="gpt-6.1-sol",
        description="Legacy — succeeded by GPT-6.2 Sol (November 17, 2026), which is stronger at the IDENTICAL $2/$10 per 1M input/output tokens with the same $0.10 cached input and $2.50 cache writes, so there is no cost argument for staying and this is kept for pinned workloads only. OpenAI has published no shutdown date for this id, so nothing expires. Generally available September 29, 2026, announced at DevDay: an upgrade to GPT-6 Sol for agentic coding, computer use, and professional work that OpenAI positioned as near-Astra intelligence at a fifth of Astra's token price. It is still the right target for ONE thing GPT-6.2 Sol has not been given: the Ultrafast service tier, documented on this id and not on the 6.2 pair (see below). Priced identically to GPT-6 Sol at $2/$10 per 1M input/output tokens, with cache writes also unchanged at $2.50 — the one price that moved is CACHED INPUT, halved from $0.20 to $0.10, i.e. 5% of the input rate where the rest of the family reads at 10%. Past 272K input tokens the whole request bills at 2x input / 1.5x output ($4/$15). 1.05M context window (922K of it input), 128K max output, text and image input (plus PDF), structured outputs, prompt caching. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. But the EFFORT SCALE is Astra's, not GPT-6 Sol's: effort runs low through max and defaults to medium, and `none`/`minimal` return a 400 — so unlike GPT-6 Sol there is no effort level at which Chat Completions will call function tools, and tool calling is Responses-only. This is NOT a GPT-6.1 family trait: GPT-6.1 Terra restores `none`, so the two 6.1 models have different effort scales and only Terra can call tools over Chat Completions. `reasoning.mode: \"pro\"` is NOT documented for this tier and is therefore not offered here. There is no GPT-6.1 Astra: OpenAI cancelled it over internal safety findings. An Ultrafast speed tier is now live on this model too: `service_tier: \"ultrafast\"` on the Responses API, rolled out October 8, 2026 at 6x both prices ($12/$60), API access open to developers while the ChatGPT and Codex side is gated. It is a service tier on this same id — `gpt-6.1-sol-ultrafast` would 404.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        cache_read_cost_hint=0.10,  # 5% of input — half the rest of GPT-6's 10%
        cache_write_cost_hint=2.5,  # Cache writes: 1.25x input
    ),
    # GPT-6 (Astra) — generally available September 3, 2026. The flagship until
    # GPT-6.2 Astra took that slot on November 17, 2026.
    "gpt-6-astra": ModelConfig(
        model_identifier="gpt-6-astra",
        name="gpt-6-astra",
        description="Legacy, two generations behind — succeeded by GPT-6.2 Astra (November 17, 2026), which is both stronger and cheaper on every column ($8/$40 against the $10/$50 below, cached input $0.40 against $1.00 because 6.2 reads cache at 5% of input rather than 10%), and then by GPT-6.3 ASTRA (December 11, 2026) at those identical 6.2 rates, so NEW WORK BELONGS ON 6.3 — not on the 6.2 entry above, which this file also marks legacy — and this is kept for pinned workloads only. OpenAI has published no shutdown date for this id, so nothing expires. IT WAS OpenAI's flagship and most capable model from September 3, 2026 until that release, and the description below is retained because the capability notes still apply to pinned traffic: a single dense reasoning model for complex coding, reasoning, and long-horizon agentic work. It had already stopped being the newest model well before 6.2 — GPT-6 Sol and GPT-6 Luna shipped September 22, 2026 beneath it, GPT-6.1 Sol on September 29, GPT-6.1 Terra on October 26. 1.05M context window, 128K max output. $10/$50 per 1M input/output tokens, with cached input at $1 and cache writes at $12.50; past 272K input tokens the whole request bills at $20/$2/$75. Effort is the biggest cost dial — Artificial Analysis measures a 3.6x swing from low to max. Its parameter contract differs from GPT-5.6: temperature, top_p, top_logprobs (and logprobs on Chat Completions) are removed, prompt_cache_retention is replaced by prompt_cache_options.ttl, and the effort scale drops none/minimal — unlike Sol and Luna, Astra returns a 400 on `none` (GPT-6.1 Sol and both GPT-6.2 models share that restriction). Tool calling requires the Responses API; `max` effort is Responses-only. Appending -fast to the model id runs it at up to 2x speed for 2x the price, and the Ultrafast service tier (announced at DevDay, live on this model) runs up to 6x faster at 6x the price — $60/$300, a tier the 6.2 pair has NOT been given, so Ultrafast is a reason to stay here. One piece of history worth keeping, because it explains the gap: OpenAI cancelled GPT-6.1 Astra, its planned October successor, over internal safety findings, confirmed publicly at DevDay on September 29, 2026 — which is why this model held the ceiling for ten weeks longer than the release cadence implied, and why the successor arrived as 6.2 rather than 6.1.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=10.0,
        output_cost_hint=50.0,
        cache_read_cost_hint=1.0,  # OpenAI cached input: 10% of input rate
        cache_write_cost_hint=12.5,  # Cache writes: 1.25x input
    ),
    # GPT-6 Sol / Luna — generally available September 22, 2026. Luna is still
    # the cheapest route to GPT-6-generation reasoning; Sol was superseded by
    # GPT-6.1 Sol seven days after it shipped.
    "gpt-6-sol": ModelConfig(
        model_identifier="gpt-6-sol",
        name="gpt-6-sol",
        description="Legacy, two generations behind — succeeded by GPT-6.1 Sol (September 29, 2026), which is stronger at the SAME $2/$10 per 1M input/output tokens and reads cached input at half the price ($0.10 vs $0.20), and then by GPT-6.2 Sol (November 17, 2026) at those identical rates again, so new Sol-tier work belongs on 6.2 and this is kept for pinned workloads only. Generally available September 22, 2026 alongside GPT-6 Luna. It is still the right target for one thing NEITHER later Sol can do: effort `none`, which is what Chat Completions requires to call function tools — GPT-6.1 Sol and GPT-6.2 Sol both 400 on `none`, putting every tool call on the Responses API. It is also the tier that documents `reasoning.mode: \"pro\"`, which OpenAI has documented for neither 6.1 nor 6.2 — so this entry and GPT-6 Astra are the only GPT-6 models here offering pro mode, and both are superseded. Carries the GPT-6 advances into a cost-efficient high-end tier, reaching an estimated 90-95% of Astra's practical capability at roughly a fifth the cost per task. Cache writes $2.50. These are standard rates, not a promotion. Past 272K input tokens the whole request bills at 2x input / 1.5x output ($4/$15). 1.05M context window (922K of it input), 128K max output, text and image input. Effort runs none through max and defaults to medium. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl (e.g. \"30m\"). Pro is `reasoning.mode`, not a separate model id.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        cache_read_cost_hint=0.20,  # GPT-6 cached input: 10% of input rate
        cache_write_cost_hint=2.5,  # Cache writes: 1.25x input
    ),
    "gpt-6-luna": ModelConfig(
        model_identifier="gpt-6-luna",
        name="gpt-6-luna",
        description="The fast, cost-efficient tier of the GPT-6 family (generally available September 22, 2026), for high-volume, latency-sensitive work: extraction, classification, structured summarisation and lightweight agentic steps. Still current, and still the cheapest entry in this catalog: the September 29, 2026 GPT-6.1 release covered the Sol tier only, the November 17, 2026 GPT-6.2 release covered Astra and Sol only, and the December 11, 2026 GPT-6.3 release covered Astra alone, so there is no GPT-6.1 Luna, no GPT-6.2 Luna and no GPT-6.3 Luna — all three ids 404 — and this remains the cheap tier to steer to. THREE CONSECUTIVE RELEASES HAVE NOW SKIPPED THIS TIER, which is the reason to stop expecting a successor and plan around this entry rather than waiting for one. OpenAI positions it as matching the previous generation's flagship quality at roughly a tenth of its cost. Priced at $0.10/$0.50 per 1M input/output tokens — half GPT-5.6 Luna's $0.20/$1.20 and the cheapest model in this catalog — with cached input at $0.01 and cache writes at $0.125. These are standard rates, not a promotion. Past 272K input tokens the whole request bills at 2x input / 1.5x output. 1.05M context window (922K of it input), 128K max output, text and image input. Effort runs none through max and defaults to medium; `none` is what Chat Completions requires to call function tools, and anything above it needs the Responses API. Same parameter contract as the rest of GPT-6: temperature, top_p, top_logprobs and logprobs are removed, and prompt_cache_retention is replaced by prompt_cache_options.ttl. Pro is `reasoning.mode`, not a separate model id.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=0.10,
        output_cost_hint=0.50,
        cache_read_cost_hint=0.01,  # GPT-6 cached input: 10% of input rate
        cache_write_cost_hint=0.125,  # Cache writes: 1.25x input
    ),
    # GPT-5.6 series (Sol / Terra / Luna) — generally available July 9, 2026.
    # gpt-5.6 is an API alias for gpt-5.6-sol.
    "gpt-5.6-sol": ModelConfig(
        model_identifier="gpt-5.6-sol",
        name="gpt-5.6-sol",
        description="Legacy, and as of December 7, 2026 there is NO ARGUMENT LEFT FOR IT ON EITHER AXIS — succeeded by GPT-6 Astra (September 3, 2026) as OpenAI's flagship and then undercut by GPT-6 Sol (September 22, 2026), which is stronger and now costs two-fifths of its input price and a third of its output ($2/$10 against the $5/$30 below). Kept for pinned workloads only. The highest-intelligence tier of the GPT-5.6 family, built for complex coding, reasoning, and long-horizon agentic work. 1M context window. Available in the API as gpt-5.6-sol (alias: gpt-5.6). THE PROMOTION IS OVER AND THE RATE IS BACK TO $5/$30, cached input $0.50 — this is the one price in this file that moved at the December 7, 2026 audit, and the hints below carry the new rate. The August 21, 2026 cut to $4/$20 was promotional, worded \"through at least November 21, 2026\", and three audits in a row (November 4, 23 and 30) refused to raise the hints on the calendar alone because A FLOOR LAPSING IS NOT A PRICE CHANGE: OpenAI commits to holding a promotional price until at least the floor and never commits to raising it afterwards, so an audit that had doubled these on November 21 would have over-billed the model by 25% input / 50% output for six weeks. The trigger those audits named — an OBSERVED PUBLISHED RATE — has now arrived from two first-party pages at once: OpenAI's model page for this id shows $5/$30, and the ChatGPT Work/Codex token rate card lists $5.00 input / $0.50 cached / $30.00 output. That is also exactly the successor figure the November 23 audit had recorded from a single customer email, so the email was right and the rule still correctly declined to act on it until a page showed it. COSTING TRAFFIC ACROSS THE BOUNDARY NEEDS BOTH RATES: a request dated on or before roughly November 30, 2026 was billed $4/$20 with $0.40 cached input and must be reconstructed at those figures, not these — the reverse of the Gemini 4 Carbon trap in google.py, where the hints ran ahead of a scheduled step-up rather than behind an unscheduled one. OpenAI published no dated announcement of the restoration, so the exact switch moment is unknown and only the two endpoints are solid. ONE STALE MIRROR TO IGNORE when re-checking: help-lb.openai.com still serves $4/$0.40/$20 for this id, but it is a load-balancer copy that also omits GPT-6.2 Astra and the entire Terra/Luna tier, and the canonical help.openai.com article contradicts it. At $5/$30 this model now costs the same as GPT-5.5 (which previously undercut it on nothing and now ties it) and 62% of GPT-6.2 Astra's input price with 75% of its output ($8/$40) for a fraction of Astra's capability, so the case for keeping the entry rests on pinned workloads alone. RETIRING FROM CHATGPT ON DECEMBER 23, 2026, WHICH IS NOT AN API DATE: OpenAI's November 23, 2026 notice removes this model from ChatGPT's Chat tab and from ChatGPT Work and Codex on that date, and names no other surface. The API deprecations page still lists NO shutdown date for any GPT-5.6 id, and OpenAI's own reply on the announcement says this model stays reachable afterwards through Daybreak Blue. Do NOT delete this entry over December 23 — it is the same product-surface-vs-API split as gpt-5.5's October 14, 2026 ChatGPT retirement.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        # STANDARD tier, restored on or before December 7, 2026 when the
        # August 21, 2026 promotional $4/$20/$0.40 ended. Costing traffic dated
        # on or before roughly November 30, 2026 must use the promotional rate
        # instead; see this entry's description for why only the two endpoints
        # are solid and the exact switch moment is not.
        input_cost_hint=5.0,
        output_cost_hint=30.0,
        cache_read_cost_hint=0.5,  # OpenAI cached input: 10% of input rate
        cache_write_cost_hint=6.25,  # Explicit GPT-5.6 cache writes: 1.25x input
    ),
    "gpt-5.6-terra": ModelConfig(
        model_identifier="gpt-5.6-terra",
        name="gpt-5.6-terra",
        description="Legacy — succeeded by GPT-6.1 Terra (October 26, 2026), which is the mid-tier successor this entry spent three audits recording as nonexistent: OpenAI skipped Terra in the GPT-6 release (Astra, Sol and Luna only) and then brought the tier back one generation later. The successor is better on both axes at once — OpenAI measures it 15 percentage points higher at medium effort — and HALF the price or less ($1/$5 against the $2/$12 below), so this is kept for pinned workloads only and there is no cost argument left for it. RETIRING FROM CHATGPT WORK AND CODEX ON DECEMBER 23, 2026, WHICH IS NOT AN API DATE: OpenAI's November 23, 2026 notice removes this model from ChatGPT Work and Codex on that date (GPT-5.6 Sol goes from the Chat tab the same day; GPT-5.6 Luna stays in Work and Codex). The notice names those product surfaces and nothing else, and the API deprecations page still lists NO shutdown date for any GPT-5.6 id, so do NOT delete this entry over December 23. The balanced mid-tier of the GPT-5.6 family (July 9, 2026), delivering strong reasoning and agentic performance at well under half the cost of GPT-5.6 Sol. A July 30, 2026 price cut lowered it to $2/$12 per 1M input/output tokens (from $2.50/$15). 1M context window. Migration is close to a drop-in — both take max_completion_tokens, reject the sampling parameters, and accept effort `none` — but re-cost it rather than assuming parity: GPT-6.1 Terra reads cached input at 5% of its input rate where this model reads at 10%. OpenAI announced no deprecation for this model alongside the GPT-6.1 Terra release, so it is superseded, not expiring, and has no published API shutdown date.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=12.0,
        cache_read_cost_hint=0.2,  # OpenAI cached input: 10% of input rate
        cache_write_cost_hint=2.5,  # Explicit GPT-5.6 cache writes: 1.25x input
    ),
    "gpt-5.6-luna": ModelConfig(
        model_identifier="gpt-5.6-luna",
        name="gpt-5.6-luna",
        description="Legacy — succeeded by GPT-6 Luna (September 22, 2026), which is stronger and half the price ($0.10/$0.50 vs $0.20/$1.20), so this is kept for pinned workloads only. The fastest and most cost-efficient tier of the GPT-5.6 family (July 9, 2026), optimized for high-throughput, latency-sensitive workloads. A July 30, 2026 price cut lowered it ~80% to $0.20/$1.20 per 1M input/output tokens (from $1/$6). 1M context window. Both remain available: OpenAI has announced no API deprecation date for the GPT-5.6 family.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=0.20,
        output_cost_hint=1.20,
        cache_read_cost_hint=0.02,  # OpenAI cached input: 10% of input rate
        cache_write_cost_hint=0.25,  # Explicit GPT-5.6 cache writes: 1.25x input
    ),
    # GPT-5.5 series (released April 23, 2026) — succeeded by the GPT-5.6 family
    "gpt-5.5": ModelConfig(
        model_identifier="gpt-5.5",
        name="gpt-5.5",
        description="GPT-5.5 (released April 23, 2026) — previous flagship, superseded by GPT-5.6 Sol. Strong coding and agentic model (82.7% on Terminal-Bench 2.0, 58.6% on SWE-Bench Pro) with a 1M context window. Note that it is not the cheaper choice either: at $5/$30 it is 2.5x GPT-6 Sol's $2/$10, which is newer and more capable. ITS COMPARISON AGAINST GPT-5.6 SOL FLIPPED ON ITS OWN AT THE DECEMBER 7, 2026 AUDIT, WITHOUT THIS ENTRY'S PRICE MOVING: through roughly November 30, 2026 this model cost MORE than GPT-5.6 Sol, whose August 21, 2026 promotional rate was $4/$20; that promotion has now ended and Sol is back to $5/$30 with $0.50 cached input, so the two are IDENTICALLY PRICED on all three columns and the choice between them is capability-only (Sol is the newer and stronger of the pair, so it remains the better of two legacy entries). Earlier audits recorded this entry as the more expensive one, which is no longer true. Kept for pinned workloads only. Do NOT delete it over the October 14, 2026 dates — there are now TWO and neither touches this model's API availability. That day GPT-5.5 was retired from ChatGPT, ChatGPT Work and Codex, which OpenAI's release notes say explicitly does not affect API access; the same day OpenAI announced the January 14, 2027 API shutdown of the GPT-4 SERIES (gpt-4o, gpt-4o mini, gpt-4.1, gpt-4.1 mini — see those entries below), which does not include gpt-5.5. Neither gpt-5.5 nor any dated snapshot of it appears on OpenAI's deprecations page as of the October 19, 2026 audit, so it has no published API shutdown date.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=5.0,
        output_cost_hint=30.0,
        cache_read_cost_hint=0.5,  # OpenAI cached input: 10% of input rate
    ),
    "gpt-5.5-pro": ModelConfig(
        model_identifier="gpt-5.5-pro",
        name="gpt-5.5-pro",
        description="GPT-5.5 Pro (April 23, 2026) — high-accuracy model for mission-critical agentic and reasoning tasks. Responses API, 1M context window.",
        support_images=True,
        support_files=True,
        support_streaming=False,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        api_path="/responses",
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=30.0,
        output_cost_hint=180.0,
        # GPT-5.5 Pro has no cached-input discount. Leaving the cache-read
        # rate undeclared makes finance bill cached tokens at the input rate.
    ),
    # GPT-5.4 series (released March 2026) — two generations old, superseded by the GPT-5.6 family
    "gpt-5.4": ModelConfig(
        model_identifier="gpt-5.4",
        name="gpt-5.4",
        description="GPT-5.4 (March 5, 2026) — two generations old, superseded by the GPT-5.6 family. 1M context window, built-in computer use, and improved deep research. No longer a cost saving: at $2.50/$15 it is priced above both GPT-5.6 Terra ($2/$12) and GPT-6 Sol ($2/$10), each newer and stronger. Kept for pinned workloads only.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=2.50,
        output_cost_hint=15.0,
        cache_read_cost_hint=0.25,  # OpenAI cached input: 10% of input rate
    ),
    "gpt-5.4-pro": ModelConfig(
        model_identifier="gpt-5.4-pro",
        name="gpt-5.4-pro",
        description="GPT-5.4 Pro (March 2026) — high-accuracy Responses API model for mission-critical agentic tasks. 1M context window with built-in computer use.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=False,
        supports_tool_call=True,
        reasoning=True,
        api_path="/responses",
        maximum_context_tokens=1050000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=30.0,
        output_cost_hint=180.0,
        cache_read_cost_hint=3.0,  # OpenAI cached input: 10% of input rate
    ),
    "gpt-5.4-mini": ModelConfig(
        model_identifier="gpt-5.4-mini",
        name="gpt-5.4-mini",
        description="GPT-5.4 Mini is a smaller, faster GPT-5.4 variant with strong reasoning at lower cost. 400K context window. Released March 17, 2026. Superseded on price and capability by GPT-6 Luna ($0.10/$0.50 vs $0.75/$4.50) and GPT-5.6 Luna ($0.20/$1.20), both of which carry a 1M context window; Mini remains the current small model on the 5.4 line.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=400000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=0.75,
        output_cost_hint=4.50,
        cache_read_cost_hint=0.075,  # OpenAI cached input: 10% of input rate
    ),
    "gpt-5.4-nano": ModelConfig(
        model_identifier="gpt-5.4-nano",
        name="gpt-5.4-nano",
        description="DEPRECATED, WITH A SHUTDOWN DATE — OpenAI announced the retirement of GPT-5.4 Nano on October 1, 2026 and removes it from the API on April 1, 2027, naming gpt-6-luna as the replacement. It is ONE OF THREE models in this catalog with an announced end date, and not the first to go: gpt-4.1 and gpt-4.1-mini are removed on January 14, 2027 under the separate October 14, 2026 GPT-4 series notice, eleven weeks before this one. (Earlier audits called this the only such model, which stopped being true when those two gained dates.) Treat it as a migration target and do not start new work on it; it is kept here only so pinned workloads keep resolving until then. Released March 17, 2026 as the most cost-effective GPT-5.4 variant, optimized for latency. 400K context window. The named replacement is also the cheaper one on both sides: GPT-6 Luna at $0.10/$0.50 is half its input price and a fifth of its output price, with a 1M context window (GPT-5.6 Luna is the other way out, matching its input price at a lower output price, $1.20 vs $1.25). OpenAI deprecated gpt-5.1 and gpt-5.3-codex in the same October 1, 2026 notice, for the same April 1, 2027 shutdown and both pointed at gpt-6-sol; neither is catalogued here. Six months is OpenAI's stated minimum notice for a generally available model — but it is not always honoured: gpt-5.4-cyber was announced on September 11, 2026 and removed on October 1, twenty days later.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=True,
        maximum_context_tokens=400000,
        maximum_output_tokens=128000,
        token_param_name="max_completion_tokens",
        supports_temperature=False,
        input_cost_hint=0.20,
        output_cost_hint=1.25,
        cache_read_cost_hint=0.02,  # OpenAI cached input: 10% of input rate
    ),
    # GPT-4.1 series (standard models, use max_tokens)
    "gpt-4.1": ModelConfig(
        model_identifier="gpt-4.1",
        name="gpt-4.1",
        description="DEPRECATED, WITH A SHUTDOWN DATE — OpenAI announced the retirement of the GPT-4 series on October 14, 2026 and removes gpt-4.1 from the API on JANUARY 14, 2027, naming gpt-6-luna as the replacement; the `gpt-4.1-2025-04-14` snapshot and any fine-tune of it go on the same date. This is a reversal of what earlier audits recorded here — through October 12, 2026 OpenAI had published no API shutdown for this model, and the October dates circulating for it traced to ChatGPT or to Azure/Foundry rather than the API. Do not start new work on it. General-purpose non-reasoning model with a 1M token context window, retired from ChatGPT on February 13, 2026 (a separate, earlier event that left the API untouched). At $2/$8 there is no cost argument left either: the named replacement GPT-6 Luna is a twentieth of it at $0.10/$0.50 and reasons besides, and GPT-6 Sol matches its input price at $2/$10. Migration is not a drop-in — GPT-6 Luna takes max_completion_tokens rather than max_tokens, rejects temperature/top_p/logprobs and the frequency and presence penalties, and needs effort `none` for Chat Completions tool calls. Three months' notice is short of the six OpenAI's policy states for a generally available model, so treat January 14 as firm. Azure keeps its own schedule and lists April 14, 2027 for the same model. Note that OpenAI began winding down the self-serve fine-tuning platform on May 8, 2026 — existing fine-tunes still serve until their base model is retired, which is now this date.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=False,
        maximum_context_tokens=1047576,
        maximum_output_tokens=32768,
        token_param_name="max_tokens",
        supports_temperature=True,
        input_cost_hint=2.0,
        output_cost_hint=8.0,
        cache_read_cost_hint=0.50,  # OpenAI cached input: 25% of input for gpt-4.1
    ),
    "gpt-4.1-mini": ModelConfig(
        model_identifier="gpt-4.1-mini",
        name="gpt-4.1-mini",
        description="DEPRECATED, WITH A SHUTDOWN DATE — covered by the same October 14, 2026 GPT-4 series notice as gpt-4.1 above: removed from the API on JANUARY 14, 2027, replacement gpt-6-luna, with the `gpt-4.1-mini-2025-04-14` snapshot and any fine-tune of it on the same date. Earlier audits recorded no shutdown date here; that is no longer the case, so do not start new work on it. Smaller GPT-4.1 with a 1M token context window, retired from ChatGPT on February 13, 2026 (a separate event that left the API untouched). The named replacement is also the cheaper one: GPT-6 Luna undercuts it four-fold ($0.10/$0.50 vs $0.40/$1.60) and reasons besides, but takes max_completion_tokens and rejects temperature, top_p and the sampling penalties, so the swap is a parameter change as well as an id change. Azure lists April 14, 2027 for the same model and is not bound by the API date.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        reasoning=False,
        maximum_context_tokens=1047576,
        maximum_output_tokens=32768,
        token_param_name="max_tokens",
        supports_temperature=True,
        input_cost_hint=0.40,
        output_cost_hint=1.60,
        cache_read_cost_hint=0.10,  # OpenAI cached input: 25% of input for gpt-4.1
    ),
}


OPENAI_PARAMETERS: list[ParameterConfig] = [
    ParameterConfig(
        field_name="temperature",
        display_name="Temperature",
        description="Controls randomness in responses. Higher values (e.g., 0.8) make output more random.",
        parameter_type=ParameterType.NUMBER,
        default_value=1.0,
        min_value=0,
        max_value=2,
        step=0.1,
        unsupported_models=list(_NO_TEMPERATURE_MODELS),
    ),
    ParameterConfig(
        field_name="max_tokens",
        display_name="Max Tokens",
        description="Maximum tokens in response (for standard models).",
        parameter_type=ParameterType.NUMBER,
        min_value=1,
        max_value={
            "gpt-4.1": 32768,
            "gpt-4.1-mini": 32768,
            "default": 32768,
        },
        unsupported_models=list(_NO_TEMPERATURE_MODELS),
    ),
    ParameterConfig(
        field_name="max_completion_tokens",
        display_name="Max Completion Tokens",
        description="Maximum tokens in response including reasoning tokens (for reasoning models).",
        parameter_type=ParameterType.NUMBER,
        min_value=1,
        # EVERY new reasoning model needs a key here. The `default` is 100000,
        # which is BELOW every model actually in this catalog, so a model left
        # out is not merely undeclared — it is capped 28K short of its real
        # 128K ceiling, and `load_llm_models` writes that wrong cap into the
        # LLMModel row. Nothing fails loudly; the model just stops being able
        # to produce its longest answers.
        #
        # THIS IS NOT AN OPENAI-SPECIFIC HAZARD. Every provider in this package
        # keeps a hand-written map beside its catalog with a `default` that
        # matches no model, and the defaults miss in BOTH directions:
        # Anthropic's `max_tokens` defaults to 8192 against entries declaring
        # 128000 (the worst instance, ~120K short), while Google's
        # `max_output_tokens` defaults to 65536 against Carbon's and Argon's
        # 32768, which fails the other way round — a missing key there
        # advertises a model ABOVE its real cap and turns allowed requests into
        # provider 400s rather than short answers.
        #
        # ONE SHARED CHECK COVERS THESE, NOT ALL OF THEM, and the difference
        # matters enough to name: `assert_output_cap_map_matches_catalog`
        # (tests/utils/assertions.py) is applied to OpenAI's two maps,
        # Anthropic, Google, DeepSeek and xAI. GROQ IS DELIBERATELY EXCLUDED
        # from the VALUE check because its map ALREADY disagrees with its own
        # catalog on 6 of 8 keyed models, in the over-advertising direction,
        # and choosing which side is right needs Groq's published limits rather
        # than a guess — `test_groq_output_cap_map_still_diverges_exactly_as_
        # recorded` in `tests/models/test_output_cap_coverage.py` pins that
        # divergence so it cannot grow unnoticed, still requires every Groq
        # model to HAVE a key, and records what finishing it requires. Do not
        # restore a blanket "every provider is guarded" claim here: that
        # sentence was written at the November 23, 2026 audit and was false
        # when written, which is how the Groq divergence surfaced at review.
        # Two of the cross-references in the first version of this note were
        # wrong as well, in the same commit whose point was accurate coverage
        # claims — so verify a pointer here against the file before trusting
        # it, and keep this list in step with the tests rather than with
        # intent.
        # `server/core/llms/bedrock.py` keeps its own map on the Django side and
        # is outside this package's tests.
        max_value={
            "gpt-6.3-astra": 128000,
            "gpt-6.2-astra": 128000,
            "gpt-6.2-sol": 128000,
            "gpt-6.1-terra": 128000,
            "gpt-6.1-sol": 128000,
            "gpt-6-astra": 128000,
            "gpt-6-sol": 128000,
            "gpt-6-luna": 128000,
            "gpt-5.6-sol": 128000,
            "gpt-5.6-terra": 128000,
            "gpt-5.6-luna": 128000,
            "gpt-5.5": 128000,
            "gpt-5.5-pro": 128000,
            "gpt-5.4": 128000,
            "gpt-5.4-pro": 128000,
            "gpt-5.4-mini": 128000,
            "gpt-5.4-nano": 128000,
            "default": 100000,
        },
        supported_models=list(_NO_TEMPERATURE_MODELS),
    ),
    ParameterConfig(
        field_name="frequency_penalty",
        display_name="Frequency Penalty",
        description="Penalize new tokens based on their frequency in the text so far.",
        parameter_type=ParameterType.NUMBER,
        default_value=0,
        min_value=-2,
        max_value=2,
        step=0.1,
        supported_models=list(_GPT41_MODELS),
    ),
    ParameterConfig(
        field_name="presence_penalty",
        display_name="Presence Penalty",
        description="Penalize new tokens based on whether they appear in the text so far.",
        parameter_type=ParameterType.NUMBER,
        default_value=0,
        min_value=-2,
        max_value=2,
        step=0.1,
        supported_models=list(_GPT41_MODELS),
    ),
    ParameterConfig(
        field_name="reasoning_effort",
        display_name="Reasoning Effort",
        description="Constrains effort on reasoning for reasoning models.",
        parameter_type=ParameterType.SELECT,
        default_value="medium",
        options=["none", "low", "medium", "high", "xhigh", "max"],
        supported_models=list(_REASONING_MODELS | _REASONING_TIER_MODELS),
    ),
    ParameterConfig(
        field_name="reasoning_mode",
        display_name="Reasoning Mode",
        description="Use pro mode for additional model work on difficult tasks. Pro mode requires the Responses API.",
        parameter_type=ParameterType.SELECT,
        default_value="standard",
        options=["standard", "pro"],
        # Deliberately NOT `_GPT6_MODELS`: OpenAI documents `reasoning.mode` on
        # GPT-5.6, Astra and GPT-6 Sol/Luna, but not on the GPT-6.1 tier and
        # not on GPT-6.2 or GPT-6.3 either. An undocumented mode offered in a
        # dropdown is a 400 waiting to be picked, so 6.1, 6.2 and 6.3 are all
        # excluded until OpenAI publishes it. Note this means the newest model
        # in the catalog (GPT-6.3 Astra) offers no pro mode while GPT-6 Astra,
        # three releases behind it, does — correct, not an oversight, and now
        # true across three consecutive releases rather than one.
        supported_models=list(
            _GPT56_MODELS | _GPT6_ASTRA_MODELS | _GPT6_SOL_LUNA_MODELS
        ),
    ),
    ParameterConfig(
        field_name="verbosity",
        display_name="Verbosity",
        description="Controls the verbosity of the model's response. Available for GPT-5 models to adjust response detail level.",
        parameter_type=ParameterType.SELECT,
        default_value="medium",
        options=["low", "medium", "high"],
        supported_models=list(_REASONING_TIER_MODELS),
    ),
]


_REASONING_EFFORT_OPTIONS = {
    # Astra dropped `none` (and `minimal`); `max` is Responses-only.
    **{
        model: ["low", "medium", "high", "xhigh", "max"]
        for model in _GPT6_ASTRA_MODELS
    },
    # GPT-6.1 Sol follows Astra here, not the GPT-6 Sol it succeeds: OpenAI's
    # model page lists low through max and marks `none` and `minimal` as not
    # supported. Offering `none` because the tier name matches GPT-6 Sol's would
    # put a 400 behind a UI dropdown.
    **{
        model: ["low", "medium", "high", "xhigh", "max"]
        for model in _GPT61_SOL_MODELS
    },
    # GPT-6.2 Astra and Sol both follow Astra's scale: low through max, with
    # `none` and `minimal` returning a 400. Unlike GPT-6.1 this is uniform
    # across the tier, so one comprehension covers both — but it does mean the
    # 6.2 Sol that succeeds GPT-6.1 Sol keeps 6.1 Sol's narrower scale rather
    # than reaching back to GPT-6 Sol's, and that neither 6.2 model can call
    # function tools over Chat Completions.
    **{
        model: ["low", "medium", "high", "xhigh", "max"]
        for model in _GPT62_MODELS
    },
    # GPT-6.3 Astra keeps that scale unchanged — OpenAI's model page lists low
    # through max for a fixed effort — so tool calling stays Responses-only
    # here too. What it ADDS is persistent reasoning, and that is not a sixth
    # level: the same page says to OMIT reasoning effort when using it, and
    # this list is the set of values the client sends ONE of, so "send nothing"
    # has no spelling here. Adding a `persistent` option would put a value
    # OpenAI does not document behind a dropdown; a caller that wants the mode
    # drops the parameter at the call site instead. See `_GPT63_MODELS`.
    **{
        model: ["low", "medium", "high", "xhigh", "max"]
        for model in _GPT63_MODELS
    },
    # GPT-6.1 Terra does NOT follow its 6.1 sibling: it restores `none`, giving
    # it all six levels. Inheriting Sol's scale here would hide the one level
    # that lets this model call function tools over Chat Completions — and
    # because the client drops any level the catalog omits, a configured
    # `effort="none"` would be silently discarded rather than rejected loudly.
    **{
        model: ["none", "low", "medium", "high", "xhigh", "max"]
        for model in _GPT61_TERRA_MODELS
    },
    # Sol and Luna put `none` back — and it is load-bearing, not cosmetic:
    # Chat Completions will only call function tools at effort `none`, so
    # withholding it forces every tool call onto the Responses API.
    **{
        model: ["none", "low", "medium", "high", "xhigh", "max"]
        for model in _GPT6_SOL_LUNA_MODELS
    },
    **{
        model: ["none", "low", "medium", "high", "xhigh", "max"]
        for model in _GPT56_MODELS
    },
    **{
        model: ["none", "low", "medium", "high", "xhigh"]
        for model in _GPT55_STANDARD_MODELS | _GPT54_STANDARD_MODELS
    },
    **{model: ["medium", "high", "xhigh"] for model in _GPT_PRO_MODELS},
}


#: Every value any OpenAI model accepts as a reasoning effort — the vocabulary a
#: configured ``effort`` is validated against, so one config survives a model
#: swap; the per-model projection is ``reasoning_effort_levels``.
REASONING_EFFORT_VALUES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def reasoning_effort_levels(model: str) -> tuple[str, ...]:
    """The reasoning efforts ``model`` accepts, or ``()`` when it takes none
    (or the catalog does not list its scale)."""
    return tuple(_REASONING_EFFORT_OPTIONS.get(_base_model_name(model), ()))


def get_parameters_for_model(model: str) -> list[ParameterConfig]:
    """Return an exact parameter contract for one OpenAI model.

    The provider importer persists parameter options per model. Keeping this
    projection in the SDK avoids a single union enum advertising values that
    OpenAI rejects for Pro and older GPT-5 models.
    """
    model_lower = model.lower()
    parameters: list[ParameterConfig] = []
    for parameter in OPENAI_PARAMETERS:
        if parameter.supported_models and model_lower not in parameter.supported_models:
            continue
        if parameter.unsupported_models and model_lower in parameter.unsupported_models:
            continue
        if parameter.field_name == "reasoning_effort":
            options = _REASONING_EFFORT_OPTIONS.get(model_lower)
            if not options:
                continue
            default = "medium" if "medium" in options else options[0]
            parameters.append(
                replace(parameter, options=options, default_value=default)
            )
            continue
        parameters.append(replace(parameter))
    return parameters


def normalize_model_name(model: str) -> str:
    """Map retired local aliases to valid OpenAI model identifiers."""
    if model.lower() == "gpt-5.6-sol-pro":
        return "gpt-5.6-sol"
    return model


def _base_model_name(model: str) -> str:
    """The catalog identity behind a request-time model spelling.

    Strips OpenAI's `-fast` latency suffix, which selects a service tier rather
    than a different model: `gpt-6-astra-fast` has the same context window,
    parameter contract and long-context surcharge as `gpt-6-astra`, only at 2x
    speed and 2x price. Stripping it in the ONE family matcher every capability
    predicate goes through is what keeps them from disagreeing — answering the
    suffix separately in each is how `-fast` came to be billed without the
    long-context surcharge while still being recognised as a GPT-6 model.
    """
    return normalize_model_name(model).lower().removesuffix("-fast")


def _matches_model_family(model: str, families: set[str]) -> bool:
    model_lower = _base_model_name(model)
    return any(
        model_lower == family or model_lower.startswith(f"{family}-20")
        for family in families
    )


def is_gpt56_model(model: str) -> bool:
    """Return whether ``model`` is a GPT-5.6 standard model or alias."""
    normalized = normalize_model_name(model).lower()
    return normalized == "gpt-5.6" or _matches_model_family(normalized, _GPT56_MODELS)


def is_gpt6_model(model: str) -> bool:
    """Return whether ``model`` is a GPT-6 model, alias, or latency variant."""
    return _matches_model_family(model, _GPT6_ALL)


def tools_require_responses_api(model: str) -> bool:
    """Return whether tool calling on ``model`` must go through /v1/responses.

    True for GPT-5.6 (Chat Completions cannot combine tools with the reasoning
    controls) and for GPT-6 Astra, which OpenAI documents as supporting Chat
    Completions for plain turns but requiring Responses for tool calling.
    GPT-6.1 Sol lands here by the same route as Astra: Chat Completions will
    only call function tools at effort `none`, and Sol rejects `none`.

    For the models that DO accept `none` — gpt-6-sol, gpt-6-luna and
    gpt-6.1-terra — this is deliberately conservative rather than forced. Chat
    Completions would carry their tool calls at that one effort level, but the
    catalog cannot see which effort a given request will run at and every call
    site here takes the medium default, so routing the whole family to
    Responses is correct for every request this code actually sends. Note the
    `none` question is per MODEL and not per tier: the two GPT-6.1 models
    disagree about it (see `_GPT61_SOL_MODELS`).
    """
    return is_gpt56_model(model) or is_gpt6_model(model)


def supports_explicit_cache_breakpoints(model: str) -> bool:
    """Return whether ``model`` accepts ``prompt_cache_breakpoint`` on content parts.

    Explicit breakpoints arrived with GPT-5.6 and carry into GPT-6; earlier
    models keep automatic prefix caching only. The breakpoints matter because
    on these models a later request reads the cache only at a position some
    earlier request wrote a breakpoint at — and the one implicit breakpoint
    OpenAI places per request does not land where the next turn diverges.
    """
    return is_gpt56_model(model) or is_gpt6_model(model)


def unsupported_request_params(model: str) -> frozenset[str]:
    """Request parameters ``model`` rejects, so the client can drop them.

    Empty for a model with no removals. Keyed off the catalog rather than a
    literal at the call site: these are passthrough kwargs, and a caller that
    sets one on a model that removed it gets a 400 rather than a warning.
    """
    for family, params in _UNSUPPORTED_REQUEST_PARAMS.items():
        if _matches_model_family(model, {family}):
            return params
    return frozenset()


def requires_responses_api(model: str) -> bool:
    """Return whether OpenAI documents the model as Responses-only/preferred."""
    if model.lower() == "gpt-5.6-sol-pro":
        return True
    return _matches_model_family(model, _GPT_PRO_MODELS)


def supports_sampling_penalties(model: str) -> bool:
    """Frequency/presence penalties are exposed only for GPT-4.1 here."""
    return _matches_model_family(model, _GPT41_MODELS)


def supports_verbosity(model: str) -> bool:
    """Return whether the model accepts OpenAI's verbosity control.

    Astra keeps it: its published removals are the sampling/logprob controls
    and `prompt_cache_retention`, and it otherwise carries GPT-5.6's API
    surface. GPT-6.1 Sol carries the same surface — OpenAI routes it exactly as
    GPT-6 (Responses API, xhigh/max effort, reasoning context, verbosity).
    """
    return _matches_model_family(model, _GPT5_MODELS) or is_gpt6_model(model)


def supports_streaming(model: str) -> bool:
    """Return the catalog's streaming capability for a model or snapshot."""
    normalized = normalize_model_name(model).lower()
    if normalized in OPENAI_MODELS:
        return OPENAI_MODELS[normalized].support_streaming
    if _matches_model_family(normalized, {"gpt-5.5-pro"}):
        return False
    return True


def supports_json_mode(model: str) -> bool:
    """Return the catalog's structured-output capability for a model."""
    normalized = normalize_model_name(model).lower()
    if normalized in OPENAI_MODELS:
        return OPENAI_MODELS[normalized].supports_json_mode
    if _matches_model_family(normalized, {"gpt-5.4-pro"}):
        return False
    return True


def get_long_context_pricing_multipliers(
    model: str | None, input_tokens: int | None
) -> tuple[float, float]:
    """Return request-wide input/output multipliers for long-context GPT-5.

    OpenAI applies the surcharge to the full request once prompt input exceeds
    272K tokens. Unknown models and requests at the boundary keep base rates.
    """
    if not model or not input_tokens or input_tokens <= LONG_CONTEXT_PRICING_THRESHOLD:
        return 1.0, 1.0
    if not _matches_model_family(model, _LONG_CONTEXT_SURCHARGE_MODELS):
        return 1.0, 1.0
    return LONG_CONTEXT_INPUT_MULTIPLIER, LONG_CONTEXT_OUTPUT_MULTIPLIER


def get_token_param_name(model: str) -> str:
    """Get the correct token parameter name for a model.

    OpenAI uses different parameter names for different model families:
    - Standard models (GPT-4o, GPT-4.1, etc.): max_tokens
    - Reasoning models (o1, o3, GPT-5): max_completion_tokens

    Args:
        model: The model identifier (e.g., "gpt-5.5", "o4-mini")

    Returns:
        The API parameter name to use for max tokens
    """
    model_lower = model.lower()

    # Check exact match first
    if model_lower in OPENAI_MODELS:
        return OPENAI_MODELS[model_lower].token_param_name

    # Check prefix for versioned models (e.g., "o1-2024-12-17", "gpt-5.2-turbo")
    for prefix in _REASONING_MODEL_PREFIXES:
        if model_lower.startswith(prefix):
            return "max_completion_tokens"

    return "max_tokens"


def supports_temperature(model: str) -> bool:
    """Check if model supports temperature parameter.

    Reasoning models and GPT-5 series don't support temperature.

    Args:
        model: The model identifier

    Returns:
        True if model supports temperature, False otherwise
    """
    model_lower = model.lower()

    # Check exact match first
    if model_lower in OPENAI_MODELS:
        return OPENAI_MODELS[model_lower].supports_temperature

    # Check prefix for versioned/unknown models
    for prefix in _REASONING_MODEL_PREFIXES:
        if model_lower.startswith(prefix):
            return False

    return True


def supports_reasoning_effort(model: str) -> bool:
    """Check if model accepts the ``reasoning_effort`` parameter.

    Only the reasoning models (o-series) and the GPT-5 family expose this
    control; sending it to a standard chat model (e.g. gpt-4.1) is a 400.

    Note: even for supported models, OpenAI rejects ``reasoning_effort`` when
    it is combined with function ``tools`` on the Chat Completions endpoint
    ("Function tools with reasoning_effort are not supported ... in
    /v1/chat/completions"). Callers must additionally gate on the absence of
    tools — this helper only answers model-level support. See
    ``OpenAIClient._apply_reasoning_effort``.

    Args:
        model: The model identifier

    Returns:
        True if the model supports reasoning_effort, False otherwise
    """
    model_lower = model.lower()

    if model_lower in _NO_TEMPERATURE_MODELS:
        return True

    # Prefix match for versioned/unknown reasoning models.
    for prefix in _REASONING_MODEL_PREFIXES:
        if model_lower.startswith(prefix):
            return True

    return False


def supports_native_mcp(model: str) -> bool:
    """Check if model supports native MCP via the Responses API.

    Native MCP allows the OpenAI API to connect directly to MCP servers
    and execute tools server-side via the Responses API endpoint.

    Note: This requires using the Responses API (/v1/responses) instead
    of the Chat Completions API (/v1/chat/completions).

    Args:
        model: The model identifier

    Returns:
        True if model supports native MCP (most OpenAI models do)
    """
    # Most OpenAI models support native MCP via Responses API
    model_lower = model.lower()

    # Check exact match first
    if model_lower in OPENAI_MODELS:
        return True

    # Check common OpenAI model prefixes
    openai_prefixes = ("gpt-4", *_REASONING_MODEL_PREFIXES)
    for prefix in openai_prefixes:
        if model_lower.startswith(prefix):
            return True

    return False
