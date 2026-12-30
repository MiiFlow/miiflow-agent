"""Anthropic model configurations."""

from typing import Dict, Optional

from .base import ModelConfig, ParameterConfig, ParameterType

# EFFECTIVE COST, NOT JUST PER-TOKEN COST: Claude Opus 4.7 and later — that is
# Opus 4.7 / 4.8 / 5 / 5.5 / 5.6, Sonnet 5 / 5.5 / 5.6, Haiku 5.5, and the
# Fable line (5, 5.1, 5.2) —
# use a newer tokenizer that emits roughly 30% MORE tokens for the same text
# than the one Opus 4.6, Sonnet 4.6 and Haiku 4.5 use. The prices below are the
# published per-token rates and are correct as written, but a like-for-like
# comparison across that boundary has to scale the newer models' token counts up
# by ~30%: Sonnet 5 at $2/$10 is not simply "cheaper than Sonnet 4.6 at $3/$15"
# on the same prompt. The exact increase depends on the content and workload
# shape, so this is a caveat for cost modelling, not a multiplier to hard-code.
#
# The boundary now runs through the Haiku line too, and this is where it bites
# hardest: Haiku 5.5 is a 10x headline price cut over Haiku 4.5 ($0.10/$0.50
# against $1/$5) but a ~1.3x token-count increase on the same text, so the real
# saving on a short prompt is ~7.7x, not 10x. See HAIKU_5_5_LONG_PROMPT_* below
# for the other direction: past 100K tokens the per-token rate itself jumps 5x.
#
# CACHE READS ARE NO LONGER A FLAT 10% OF INPUT, and the exceptions are not
# derivable from the model's tier. Anthropic's pricing page now states three
# tiers: 0.025x on Fable 5.2 / Mythos 5.2 / Fable 5.1 / Mythos 5.1, 0.05x on
# Opus 5.6, Opus 5.5, Sonnet 5.6 AND Sonnet 5.5, and 0.1x everywhere else. The
# 0.05x tier doubled on December 21, 2026 when Opus 5.6 and Sonnet 5.6 shipped
# at their predecessors' rates on every column, cache reads included. The cheapest tier grew by
# two on November 9, 2026 when the 5.2 pair shipped into it; note that 0.025x
# of Fable 5.2's lower $8 input is $0.20, so it undercuts Fable 5.1's $0.25
# in absolute terms as well as matching it as a ratio. Sonnet 5.5 joined the 0.05x tier on October 7,
# 2026 — a cut from $0.20 to $0.10 per 1M announced the same day Haiku 5.5
# shipped, with base rates and cache WRITES unchanged — so a Sonnet 5.5 entry
# carrying $0.20 bills cache reads at twice the published rate. Read each
# model's cache_read_cost_hint as a published figure, never as 0.1x of its
# input rate.
#
# PROVENANCE, AND IT IS BETTER HERE THAN FOR THE OTHER TWO PROVIDERS: the
# October 26, 2026 audit read platform.claude.com's pricing and model-
# deprecations pages DIRECTLY — Anthropic's docs host is reachable from this
# environment, while every openai.com host and ai.google.dev are not — and
# every one of the twelve entries below matches the published table exactly on
# base input, cache writes, cache reads and output. Anthropic shipped no new
# model and changed no price in the week to October 26; Claude Haiku 5.5
# (October 7) is still the newest, and every model here is listed Active with
# no deprecation and no retirement date.
#
# The October 30, 2026 audit re-confirmed all of that and changed no entry:
# Haiku 5.5 is still the newest API model, no price moved, and no deprecation
# or retirement date was published. Fable 5.1 is still the top tier — no Fable
# 5.5 had been announced as of October 28, 2026. Two things that happened in
# that week look like catalog events and are NOT, both worth recording so a
# later audit does not act on them:
#   * CLAUDE DUET (waitlist preview for US Pro and Max subscribers) is a
#     proactive assistant product built ON Opus 5.5, not a new model. It has no
#     model id and no rate card; `claude-opus-5-5` below is what it runs on.
#   * On OCTOBER 29, 2026 Haiku 4.5 stopped appearing in the model selector for
#     chat, Cowork and Design on the Free, Pro and Max plans, replaced there by
#     Haiku 5.5. That is a CONSUMER-SURFACE removal and it left the API
#     untouched — the model is still served, still $1/$5, and still in Claude
#     Code and on Team and Enterprise plans. It is precisely the kind of event
#     the Haiku 4.5 entry below warns not to read as a retirement signal, and it
#     arrived three days after that warning was written. The signal to drop that
#     entry is still a dated deprecation notice on the API, which has not been
#     sent.
#
# What DID change that week is the parameter contract, not the catalog: API
# version 2026-10-21 removes `temperature`, `top_p` and `top_k` for every model
# at once. It does not affect this file today because the SDK pin keeps requests
# on 2023-06-01, and the full reasoning lives with `_NO_TEMPERATURE_MODELS`
# below — read it before raising that pin, because the catalog and the client
# both have to change in the same commit.
#
# Two models in the pricing table are deliberately not catalogued below, both
# limited-availability: Claude Mythos 5.1 and Claude Mythos 5, priced
# identically to their Fable twins ($10/$50) but served only to organizations
# verified through Anthropic's programmes, so they would fail for every key this
# catalog serves — the same reasoning the Google and OpenAI files apply to their
# cyber-tier models. Claude Opus 4.5 and Sonnet 4.5 are also absent and for a
# different reason: both are still in the pricing table, but Sonnet 4.5 is
# deprecated with a November 30, 2026 retirement and neither was ever carried
# here, so adding them now would mean onboarding a model two months from
# shutdown.
#
# The NOVEMBER 2, 2026 audit re-read both first-party pages (pricing and the
# models overview) and changed no entry: all twelve models below still match the
# published table exactly on base input, cache writes, cache reads and output,
# and the lineup is unchanged — Fable 5.1, Opus 5.5, Sonnet 5.5 and Haiku 5.5,
# with Haiku 5.5 (October 7) still the newest and Fable 5.1 still the top tier
# a standard API key can reach. No new model, no price move and no new
# deprecation or retirement date in the week to November 2; still no Fable 5.5.
# Anthropic's docs host remains the ONLY provider page reachable from this
# environment, which is why this file is the best-sourced of the three — the
# OpenAI and Google catalogs are both carried on search-result corroboration.
#
# The NOVEMBER 4, 2026 audit read all THREE first-party pages directly —
# pricing, the models overview and model-deprecations — and changed no entry.
# Every rate below still matches the published table exactly: Fable 5.1
# $10/$50 with cache writes $12.50 and reads $0.25, Opus 5.5 $4/$20 / $5 /
# $0.20, Sonnet 5.5 $2/$10 / $2.50 / $0.10, Haiku 5.5 $0.10/$0.50 / $0.125 /
# $0.01 under 100K and five times each above it. The overview's spec columns
# match too — 1M context and 128K max output on all four current models, Jun
# 2026 cutoffs — and the lineup is unchanged, with Haiku 5.5 (October 7) still
# the newest model and Fable 5.1 still the top tier a standard API key can
# reach. Still no Fable 5.5.
#
# THE DEPRECATIONS TABLE WAS READ IN FULL and all twelve catalogued models are
# listed Active with no deprecation date, Haiku 4.5 included — now TWENTY DAYS
# past the "not sooner than October 15, 2026" floor that its entry warns not to
# read as a shutdown. That entry's reasoning is holding exactly as written, and
# the consumer-surface removal of October 29 (see above) still has no API
# counterpart.
#
# TWO NOVEMBER DATES ON THAT TABLE BELONG TO MODELS THIS FILE DOES NOT CARRY,
# recorded here so a later audit does not mistake either for one of ours:
#   * claude-sonnet-4-5-20250929 is Deprecated with a NOVEMBER 30, 2026
#     retirement (the September 30 notice, replacement claude-sonnet-5-5). It
#     has never been catalogued here, so there is nothing to remove — and that
#     notice is still the worked example the Haiku 4.5 entry points to for what
#     a real retirement signal looks like.
#   * claude-opus-4-5-20251101 is ACTIVE with a floor of "not sooner than
#     NOVEMBER 24, 2026" — the nearest Anthropic date of any kind, and a floor,
#     not a retirement. It is not catalogued (it was never carried, and
#     onboarding a model weeks from its floor would be pointless), and when
#     that date passes with the model still Active it will be the second
#     demonstration after Haiku 4.5 that these floors are not shutdowns.
#     [THAT PREDICTION DID NOT COME TRUE — CORRECTED AT THE DECEMBER 7, 2026
#     AUDIT: Anthropic deprecated Opus 4.5 on November 23, 2026, one day BEFORE
#     the floor, for a January 22, 2027 retirement. The floor still proved to
#     be no shutdown, but the model did not stay Active past it.]
# No new model, no price move and no new deprecation or retirement in the week
# to November 4.
#
# A NOTE ON THE HOST, because it moved: docs.claude.com now 302s to
# platform.claude.com, and it is that host the pages above were read from.
# It remains the ONLY provider documentation reachable from this environment.
# The other two got worse rather than better in this window: every openai.com
# host still fails to resolve, ai.google.dev still fails to resolve, and
# cloud.google.com — which earlier audits read the Vertex rate table from — now
# 301s its docs paths to docs.cloud.google.com, which the egress proxy refuses
# with a 403. So the gap in sourcing between this file and the other two has
# widened, and a cross-provider price comparison drawn from all three is not
# evidenced to the same standard in each.

#
# The NOVEMBER 9, 2026 audit read all three first-party pages again — pricing,
# the models overview and model-deprecations — and changed no model, no price
# and no limit. The lineup is unchanged: Fable 5.1, Opus 5.5, Sonnet 5.5 and
# Haiku 5.5 are the current four, Haiku 5.5 (October 7) is still the newest,
# Fable 5.1 is still the top tier a standard API key can reach, and there is
# still no Fable 5.5. Every rate below still matches the published table on all
# four columns, the overview still reports 1M context / 128K max output / Jun
# 2026 cutoffs for the current four, and the deprecations table still lists all
# twelve catalogued models Active with no deprecation date — Haiku 4.5
# included, now TWENTY-FIVE DAYS past the floor its entry warns not to read as
# a shutdown.
#
# WHAT THIS AUDIT DID CHANGE is two descriptions, and the correction came from a
# SEPARATE TABLE on the pricing page that no earlier audit had read: fast mode
# has its own section, and it prices THREE models, not one. Opus 5.5 at $8/$40
# (which its entry already carried), and Opus 5 AND Opus 4.8 at $10/$50, both in
# research preview. The Opus 5 entry described its fast mode as "2x the price"
# without the figure and the Opus 4.8 entry said only "fast mode", so a reader
# costing either had to derive the rate or guess whether one existed. Both now
# state it.
#
# Three further facts from that section that no `*_cost_hint` can hold, recorded
# once here rather than in three descriptions: fast-mode prices apply across the
# FULL context window, including requests over 200K input tokens; the
# prompt-caching and data-residency multipliers stack ON TOP of them; and fast
# mode is not available on the Batch API at all. It is also FIRST-PARTY-ONLY
# except for Opus 5.5, which Google Cloud (Anthropic managed) and Microsoft
# Foundry also offer it on. BEDROCK HAS IT FOR NO MODEL, which is why the
# Bedrock mirror in server/core/llms/bedrock.py mentions fast mode nowhere and
# must not start — the two catalogs are otherwise kept in step model for
# model, so this is a deliberate divergence rather than an omission to fix.
#
# THE TWO NOVEMBER DATES THAT ARE NOT OURS BOTH MOVED CLOSER AND NEITHER NEEDS
# ACTION: claude-opus-4-5-20251101 is still Active on its "not sooner than
# November 24, 2026" floor (fifteen days out, the nearest Anthropic date of any
# kind, and a floor rather than a retirement), and claude-sonnet-4-5-20250929 is
# still Deprecated for retirement on November 30, 2026. Neither is catalogued.
# When the Opus 4.5 floor passes with the model still Active it will be the
# second worked demonstration, after Haiku 4.5, that these floors are not
# shutdown dates. [SAME CORRECTION AS ABOVE, DECEMBER 7, 2026: it did not stay
# Active — a real dated notice arrived on November 23, 2026 for a January 22,
# 2027 retirement. Haiku 4.5 remains the only standing demonstration.]
#
# THE HOST SITUATION IS UNCHANGED: platform.claude.com is still the only
# provider documentation this environment can read, every openai.com host and
# ai.google.dev still fail to resolve, and docs.cloud.google.com is still
# refused by the proxy. This file therefore remains the best-sourced of the
# three, and the OpenAI and Google catalogs are still carried on search-result
# corroboration of their first-party pages.

# THE NOVEMBER 16, 2026 AUDIT ADDED A MODEL, the first catalog change to this
# file in six weekly audits. CLAUDE FABLE 5.2 shipped November 9, 2026 and is
# catalogued below as the new first entry. All three first-party pages were read
# directly again — pricing, the models overview and the Fable 5.2 model page —
# and the lineup Anthropic now calls current is Fable 5.2, Opus 5.5, Sonnet 5.5
# and Haiku 5.5, with the overview's recommendation unchanged (start on Opus
# 5.5; reach for Fable 5.2 when evals on Opus 5.5 at higher effort fall short).
#
# IT IS CHEAPER THAN THE MODEL IT REPLACES ON ALL FOUR COLUMNS, which is worth
# stating because it inverts the usual direction and because every previous
# audit's instinct was to expect a top-tier release to cost more: $8/$40 against
# Fable 5.1's $10/$50, cache writes $10/$16 against $12.50/$20, cache reads
# $0.20 against $0.25. Nothing about the older entries' rates moved — all twelve
# previously catalogued models still match the published table exactly on base
# input, cache writes, cache reads and output, and the deprecations table still
# lists every one of them Active with no deprecation date.
#
# THE PREDICTION THIS FILE HAS CARRIED SINCE OCTOBER 26 IS SETTLED, and it was
# settled the way the file said not to assume: five consecutive audits recorded
# "still no Fable 5.5", and what arrived was a 5.2. Do not read the version
# numbering as a roadmap.
#
# TWO THINGS ABOUT FABLE 5.2 THAT NO `*_cost_hint` CAN HOLD and that are not
# obvious from its specs, both recorded here as well as in its description:
#   * IT CANNOT RUN UNDER ZERO DATA RETENTION. Fable 5.2 requires 30-day data
#     retention and is not available under ZDR unless Anthropic expressly
#     authorizes it. No other model in this catalog carries that constraint, and
#     ModelConfig has no field for it, so a ZDR-contracted organization reading
#     only the structured fields would see a strictly-better model and migrate
#     into a 400. Fable 5.1 stays catalogued partly for them.
#   * ITS FAST MODE LAUNCHED WIDER THAN OPUS 5.5'S. $16/$80 on the Claude API,
#     plus BOTH Google Cloud routes (Anthropic managed and Google managed, where
#     Google sets its own price) and Microsoft Foundry on Anthropic-hosted
#     deployments.
#
# THE FAST-MODE TABLE NOW PRICES FIVE MODELS, NOT THREE, and one of them changed
# lifecycle state rather than price — which is the kind of move an audit that
# only diffs numbers would miss. The table reads: Fable 5.2 and Mythos 5.2 at
# $16/$80, Opus 5.5 at $8/$40, and Opus 5 / Opus 4.8 at $10/$50. Opus 5 is still
# research preview, but FAST MODE ON OPUS 4.8 IS NOW DEPRECATED — the only
# fast-mode tier so marked — while its rate stays published, so a reader costing
# from the table alone would not notice. Both descriptions now say so. Bedrock
# still has fast mode for NO model, so the Bedrock mirror in
# server/core/llms/bedrock.py continues to mention it nowhere; that remains a
# deliberate divergence from this file rather than an omission to fix.
#
# PARAMETER CONTRACT: unchanged in substance and now one model wider. Fable 5.2
# matches the Opus 5.5 / Sonnet 5.5 / Fable 5.1 shape exactly — adaptive
# thinking always on and not disablable, forced tool use (`tool_choice` of `any`
# or `tool`) a 400, and `temperature` / `top_p` / `top_k` to be omitted — so it
# needs no new set membership beyond `supports_temperature=False`, which
# `_NO_TEMPERATURE_MODELS` derives automatically. API version 2026-10-21 still
# removes the three sampling parameters for every model at once and still does
# not affect this file, because the SDK pin keeps requests on 2023-06-01; read
# `_NO_TEMPERATURE_MODELS` before raising that pin.
#
# THE TWO NOVEMBER DATES THAT ARE NOT OURS: claude-opus-4-5-20251101 is still
# Active on its "not sooner than November 24, 2026" floor, now eight days out
# and still the nearest Anthropic date of any kind; claude-sonnet-4-5-20250929
# is still Deprecated for retirement on November 30, 2026. Neither is
# catalogued. [CORRECTED AT THE DECEMBER 7, 2026 AUDIT: the Opus 4.5 half
# stopped being true on November 23, 2026, when Anthropic deprecated it for a
# January 22, 2027 retirement. Read as written on November 16, not as current.] Haiku 4.5 is now THIRTY-TWO DAYS past its own floor and still
# listed Active with no deprecation date, so the reasoning in its entry
# continues to hold and the October 29 consumer-surface removal still has no API
# counterpart.
#
# SOURCING: platform.claude.com remains the ONLY provider documentation this
# environment can read, and the gap to the other two files widened again. Every
# openai.com host still fails to resolve, and this audit additionally confirmed
# that ai.google.dev, aistudio.google.com, docs.cloud.google.com, openrouter.ai
# and every third-party aggregator tried also fail to resolve; cloud.google.com
# resolves but serves the Vertex pricing path as a contentless shell. So this
# file is first-party-verified and the OpenAI and Google catalogs are carried
# entirely on search-result corroboration — do not present a cross-provider
# price comparison drawn from all three as equally evidenced.
#
# THE DECEMBER 7, 2026 AUDIT read all three first-party pages again — the models
# overview, the pricing page and the deprecations page, all on
# platform.claude.com — and NO PRICE, CONTEXT WINDOW, OUTPUT CAP OR CAPABILITY
# FLAG CHANGED on any of the thirteen entries. Every rate in this file was
# checked against all five columns of the pricing table (base input, 5m cache
# write, 1h cache write, cache hit, output) and all thirteen match, including
# the 0.025x cache-read ratio on the Fable 5.x pair, the 0.05x on Opus 5.5 and
# Sonnet 5.5, the 0.1x everywhere else, and Sonnet 5's footnote still calling
# $2/$10 the standard price after the cancelled September 1 increase. Claude
# Fable 5.2 is still the newest Claude model and Claude Opus 5.5 still the
# recommended starting point; no Claude model this catalog carries is listed
# Deprecated, and the Mythos line (5.2, 5.1, 5) stays deliberately absent
# because it is limited to organizations verified through Anthropic's
# verification programmes. NOTHING WAS ADDED OR REMOVED.
#
# ONE CORRECTION THIS AUDIT MADE, and it is to an ARGUMENT rather than a number,
# which is why it survived two audits unnoticed: the November 23 and 30 notes
# above and the Haiku 4.5 entry below both recorded claude-opus-4-5-20251101 as
# "still Active" on a passed retirement floor, and used it as the live example
# of "a retirement floor is not a date at all". IT WAS ALREADY DEPRECATED WHEN
# THE NOVEMBER 30 AUDIT SAID THAT. Anthropic notified developers on
# NOVEMBER 23, 2026 — the same day as that audit — of an Opus 4.5 retirement on
# JANUARY 22, 2027, naming claude-opus-5-5 as the replacement, and the
# deprecations table now carries it as Deprecated with that date. The floor
# ("not sooner than November 24, 2026") and the notice therefore landed within
# a day of each other.
#   * WHY THIS MATTERS AND IS NOT PEDANTRY: the corrected fact points the SAME
#     WAY as the argument it was cited for, but it is now a far better example
#     of it. Opus 4.5 is no longer "a floor that passed with nothing happening";
#     it is a second confirmed instance of the pattern the Haiku 4.5 entry
#     predicts — a floor lapsing, then a REAL dated notice arriving separately,
#     roughly 60 days ahead of the retirement (November 23 to January 22 is 60
#     days, matching Sonnet 4.5's 61). So the distinction holds: a DEPRECATION
#     DATE is honoured, a RETIREMENT FLOOR is not a date. What changes is that
#     the floor is now evidence of nothing at all, rather than evidence of
#     safety.
#   * WHAT IT DOES NOT CHANGE: Opus 4.5 is not catalogued here, so no entry
#     needed adding or removing, and HAIKU 4.5 IS STILL ACTIVE — re-read
#     directly on this date, with no deprecation date and no retirement date,
#     FIFTY-THREE days past its own October 15, 2026 floor. Its entry still
#     stands and must not be removed over the stale floor; the signal to drop
#     it remains the arrival of a real date.
#
# THE NEAREST ANTHROPIC DATE OF ANY KIND IS NOW JANUARY 22, 2027 (Opus 4.5's
# retirement, not catalogued here). claude-sonnet-4-5-20250929 retired on
# schedule on November 30, 2026 and the table now shows it Retired, which is the
# dated-notice half of the distinction above arriving exactly as announced; it
# remains available as a deprecated model on Amazon Bedrock's bedrock-runtime
# endpoint, which is a partner lifecycle and not Anthropic's.
#
# SOURCING, DECEMBER 7, 2026: unchanged and the gap is now at its widest.
# platform.claude.com is still the only provider documentation this environment
# can read; docs.claude.com 302s to it and that redirect works. Every
# openai.com host (platform, help, developers, openai.com itself) and every
# Google host (ai.google.dev, aistudio.google.com, blog.google) fail to resolve,
# and cloud.google.com still serves the Vertex pricing path as a contentless
# shell. So this file is first-party-verified for the eighth audit running and
# the other two are not — do not present a cross-provider price comparison
# drawn from all three as equally evidenced.
#
# THE DECEMBER 11, 2026 AUDIT CHANGED NOTHING IN THIS FILE, and the negative is
# recorded rather than left implicit because the same audit added a new OpenAI
# flagship: a week in which one provider ships is not a week in which all three
# do, and an audit that assumes symmetry invents entries. All three first-party
# pages were read again on platform.claude.com — the models overview, the
# pricing page and the deprecations page — and:
#   * NO PRICE MOVED. All thirteen entries were re-checked against all five
#     columns of the pricing table (base input, 5m cache write, 1h cache write,
#     cache hit, output) and all thirteen still match, including the 0.025x
#     cache-read ratio on the Fable 5.x pair, the 0.05x on Opus 5.5 and
#     Sonnet 5.5, the 0.1x everywhere else, Haiku 5.5's two prompt-length tiers
#     ($0.10/$0.50 under 100K, $0.50/$2.50 over) and Sonnet 5's footnote still
#     calling $2/$10 the standard price.
#   * NO MODEL WAS ADDED OR REMOVED. Claude Fable 5.2 (November 9, 2026) is
#     still Anthropic's newest model and Claude Opus 5.5 still the recommended
#     starting point for most workloads. No context window, output cap or
#     capability flag changed.
#   * NO NEW DEPRECATION NOTICE. The deprecation history's most recent entry is
#     still 2026-11-23 (Opus 4.5, retiring January 22, 2027, not catalogued
#     here), so nothing dated December 2026 exists on that page at all. Every
#     model this catalog carries is listed Active.
#   * HAIKU 4.5 IS STILL ACTIVE, re-read directly on this date: no deprecation
#     date, no retirement date, FIFTY-SEVEN days past its own October 15, 2026
#     floor. Its entry stays; the signal to drop it remains the arrival of a
#     real dated notice, not a further four days of the floor being stale.
# The nearest Anthropic date of any kind is still January 22, 2027, and it is
# Opus 4.5's retirement, which this catalog does not carry — so this file has no
# scheduled work ahead of it, unlike google.py (3.8 Flash doubles January 1,
# 2027) and openai.py (gpt-4.1 pair removed January 14, 2027).
#
# SOURCING, DECEMBER 11, 2026: unchanged again, and the asymmetry got worse on
# the other side rather than better here. platform.claude.com remains readable
# and is the ninth consecutive audit at which this file is first-party-verified.
# On the same run every openai.com host (platform, developers, help, and plain
# openai.com) and every Google host (ai.google.dev, aistudio.google.com) failed
# to resolve as before, and openrouter.ai — used as an aggregator fallback at
# earlier audits — now fails too. So the new OpenAI entry added this week rests
# entirely on search-result corroboration while every number in this file was
# read off the vendor's own page. Keep that distinction when quoting across
# providers.

# THE DECEMBER 20, 2026 AUDIT CHANGED NOTHING IN THIS FILE EITHER, and the
# negative is recorded for the same reason as the December 11 one, which now has
# a second instance behind it: that week it was openai.py that gained an entry,
# this week it is google.py (GEMINI HELIUM, December 18, 2026, successor to
# Gemini 4 Hydrogen). TWO CONSECUTIVE WEEKS in which exactly one of the three
# providers shipped and it was NOT Anthropic. An audit that reasons "a model
# landed somewhere, so something must have landed here" invents entries; the
# three catalogs move independently and this file has now held still across both.
# All three first-party pages were read again on platform.claude.com — the
# models overview, the pricing page and the deprecations page — and:
#   * NO PRICE MOVED. All thirteen entries re-checked against all five columns
#     of the pricing table (base input, 5m cache write, 1h cache write, cache
#     hit, output). All thirteen still match, including the 0.025x cache-read
#     ratio on the Fable 5.x pair, the 0.05x on Opus 5.5 and Sonnet 5.5 (and
#     their $5/$8 and $2.50/$4 cache writes), the 0.1x everywhere else, Haiku
#     5.5's two prompt-length tiers ($0.10/$0.50 under 100K, $0.50/$2.50 over)
#     and Sonnet 5's footnote still calling $2/$10 the standard price.
#   * NO MODEL WAS ADDED OR REMOVED. Claude Fable 5.2 (November 9, 2026) is
#     still Anthropic's newest model, 41 days on, and Claude Opus 5.5 is still
#     the recommended starting point for most workloads — the pricing page's own
#     cost-optimization advice still opens with it by name. No context window,
#     output cap or capability flag changed.
#   * NO NEW DEPRECATION NOTICE. The deprecation history's most recent entry is
#     STILL 2026-11-23 (Opus 4.5, retiring January 22, 2027, not catalogued
#     here), so four weeks have passed with nothing added to that page. Every
#     model this catalog carries is listed Active.
#   * HAIKU 4.5 IS STILL ACTIVE, re-read directly on this date: no deprecation
#     date, no retirement date, SIXTY-SIX days past its own October 15, 2026
#     floor. The floor is now stale by more than the 60 days of notice Anthropic
#     commits to, which is worth stating plainly because it makes the floor
#     weaker evidence than ever and the entry no less correct: the signal to
#     drop it is the arrival of a real dated notice, and there is none.
# The nearest Anthropic date of any kind is still January 22, 2027 (Opus 4.5's
# retirement, not carried here), so this file still has no scheduled work ahead
# of it — unlike google.py (3.8 Flash and 3.6 Flash double on January 1, 2027,
# twelve days out and now the nearest date in any of the three files) and
# openai.py (the gpt-4.1 pair leaves the API January 14, 2027).
#
# SOURCING, DECEMBER 20, 2026: unchanged here and WORSE on the other two.
# platform.claude.com remains readable (docs.claude.com 302s to it and the
# redirect works), making this the tenth consecutive audit at which this file is
# first-party-verified. On the same run every openai.com host (platform,
# developers, help, and plain openai.com) and every Google host (ai.google.dev,
# aistudio.google.com, docs.cloud.google.com) failed to resolve as before, and
# BOTH aggregator fallbacks are now gone too — openrouter.ai since December 11
# and artificialanalysis.ai as of this audit — so the new Gemini entry added
# this week rests on search-result corroboration with no aggregator behind it,
# where every number in this file was read off the vendor's own page. Keep that
# distinction when quoting across providers.

# THE DECEMBER 21, 2026 AUDIT CORRECTED TWO DESCRIPTIONS AND MOVED NO NUMBER,
# and the class of error is worth naming because it survived SIX audits that each
# believed they had checked this file. Every audit after Fable 5.2 shipped —
# November 16, November 23, November 30, December 7, December 11 and December 20,
# all six recorded in the notes above — read the pricing table and the
# deprecations table and diffed the RATES and the LIFECYCLE ROWS, and none
# re-read the PROSE against them. So the Haiku 5.5
# entry went on calling that model "Anthropic's newest and fastest model" for
# FORTY-TWO DAYS after Claude Fable 5.2 shipped on November 9, 2026 — including
# through the November 16 audit that added Fable 5.2 as the new first entry and
# wrote "Fable 5.2 is Anthropic's newest model" into its own note three hundred
# lines above the sentence that contradicted it. The Sonnet 5.5 entry had a
# milder form of the same: "no longer Anthropic's newest model: Haiku 5.5
# shipped October 7, 2026" stayed TRUE in its conclusion while its reason went
# stale. Both are corrected below.
#   * THE LESSON FOR LATER AUDITS, and it is a procedure change rather than a
#     fact: a recency claim is as perishable as a price and nothing in a rate
#     diff will catch it. Any entry that says "newest", "current", "flagship" or
#     "most capable" has to be re-read whenever ANY model is added to the file,
#     including one added to a different tier. The rates were right the whole
#     time; the sentence a reader meets first was not.
#   * WHAT WAS NOT WRONG: "fastest" on Haiku 5.5 is a separate claim and still
#     first-party. The models overview's comparative-latency row gives it
#     "Fastest" against the current four (Sonnet 5.5 "Fast", Fable 5.2 and Opus
#     5.5 "Moderate"), so only the recency half needed correcting.
#
# EVERYTHING ELSE IN THIS FILE WAS RE-VERIFIED FIRST-PARTY AND DID NOT MOVE. All
# three pages were read again on platform.claude.com — the models overview, the
# pricing page and the deprecations page:
#   * NO PRICE MOVED. All thirteen entries re-checked against all five columns
#     of the pricing table (base input, 5m cache write, 1h cache write, cache
#     hit, output). All thirteen still match, including the 0.025x cache-read
#     ratio on the Fable 5.x pair, the 0.05x on Opus 5.5 and Sonnet 5.5, the
#     0.1x everywhere else, Haiku 5.5's two prompt-length tiers ($0.10/$0.50
#     under 100K, $0.50/$2.50 over) and Sonnet 5's footnote still calling
#     $2/$10 the standard price.
#   * NO MODEL WAS ADDED OR REMOVED. Claude Fable 5.2 is still Anthropic's
#     newest model, 42 days on, and Claude Opus 5.5 is still the recommended
#     starting point. No context window, output cap or capability flag changed;
#     the current four are still 1M context / 128K max output / Jun 2026
#     cutoffs. The Mythos line (5.2, 5.1, 5) stays deliberately absent, still
#     limited to organizations verified through an Anthropic programme.
#   * NO NEW DEPRECATION NOTICE. The deprecation history's most recent entry is
#     STILL 2026-11-23 (Opus 4.5, retiring January 22, 2027, not catalogued
#     here). Every model this catalog carries is listed Active.
#   * HAIKU 4.5 IS STILL ACTIVE, re-read directly on this date: no deprecation
#     date, no retirement date, SIXTY-SEVEN days past its own October 15, 2026
#     floor. Unchanged reasoning, unchanged conclusion — the signal to drop it
#     is a real dated notice.
#
# ONE RUMOUR, RECORDED SO IT IS NOT MISTAKEN FOR A CATALOG EVENT: a December 18,
# 2026 report says that starting with its NEXT OPUS MODEL Anthropic will decline
# some AI-pretraining research requests. That is a policy statement about an
# unreleased model; it carries no name (third parties have guessed "Opus 5.6"
# and "Opus Next", Anthropic has used neither), no id, no date and no rate card,
# and nothing on the models overview or the deprecations page references it. It
# is NOT evidence that a release is imminent and must not be pre-catalogued —
# compare the five consecutive audits that recorded "still no Fable 5.5" and got
# a 5.2 instead. The only thing to do with it is nothing.
#
# The nearest Anthropic date of any kind is still January 22, 2027 (Opus 4.5's
# retirement, not carried here), so this file still has no scheduled work ahead
# of it. The nearest API date in ANY of the three files is January 1, 2027 —
# eleven days out, in google.py, where 3.8 Flash and 3.6 Flash double — and
# openai.py's gpt-4.1 pair leaves the API on January 14, 2027. NOTE THE
# QUALIFIER: openai.py carries a nearer PRODUCT-SURFACE date, gpt-5.6-sol leaving
# ChatGPT on December 23, 2026, which changes no catalog entry but will generate
# "retired" coverage the next audit meets. "Nearest date" in these notes always
# means nearest date that moves a rate or removes an id.
#
# SOURCING, DECEMBER 21, 2026: unchanged, eleventh consecutive first-party
# audit. platform.claude.com readable (docs.claude.com 302s to it and the
# redirect works); every openai.com host and every Google host
# (ai.google.dev, aistudio.google.com, docs.cloud.google.com) still fail to
# resolve, and both aggregator fallbacks remain gone. cloud.google.com resolves
# but 301s its docs paths to the blocked host, so the Vertex rate table is still
# out of reach. Do not present a cross-provider price comparison drawn from all
# three as equally evidenced.

# THE DECEMBER 21, 2026 (SECOND) AUDIT ADDED TWO MODELS, and it is the first
# time this file has been changed twice on one date: the audit recorded
# directly above ran earlier the same day, corrected two stale recency claims,
# found no new model — and then CLAUDE OPUS 5.6 AND CLAUDE SONNET 5.6 SHIPPED
# ON DECEMBER 21, 2026, hours later. Both are catalogued below, Opus 5.6 ahead
# of Opus 5.5 and Sonnet 5.6 ahead of Sonnet 5.5, for the substring-ordering
# reason the dict's own comment gives. All three first-party pages plus both
# model pages and both what's-new pages were read on platform.claude.com.
#
# THE RUMOUR THE EARLIER AUDIT TOLD ITS SUCCESSOR TO DO NOTHING WITH WAS REAL,
# and that instruction was still the right one. That note recorded a December
# 18, 2026 report that Anthropic's NEXT OPUS would decline some AI-pretraining
# research, observed that third parties had guessed the name "Opus 5.6", and
# said it carried no id, no date and no rate card and must not be
# pre-catalogued. Three days later the model shipped, the guessed name was
# right, AND the substance checked out — the what's-new page states Opus 5.6
# declines more `frontier_llm` requests than Opus 5.5, pretraining research
# named explicitly. The lesson is NOT that the rumour should have been acted
# on: a pre-catalogued entry would have had to invent the id, the prices, the
# effort default and the retention requirement, and the thing that made this
# release costly to get wrong is precisely the parameter contract no rumour
# carried. Wait for the page; it arrives.
#
# THE RELEASE IS UNUSUAL IN THE ONE WAY THAT MATTERS TO A COST MODEL: NEITHER
# MODEL MOVED A PRICE. Opus 5.6 bills exactly as Opus 5.5 does on all five
# columns ($4/$20, cache reads $0.20, writes $5/$8) and Sonnet 5.6 exactly as
# Sonnet 5.5 ($2/$10, $0.10, $2.50/$4). Every previous generation step in this
# file changed at least one number — Fable 5.1 to 5.2 cut all four, Opus 5 to
# 5.5 cut input and output, Sonnet 5.5's cache reads halved mid-life — so an
# audit that diffs rate tables alone would see this release as a no-op. It is
# not: the 0.05x cache-read tier DOUBLED in membership (now Opus 5.6, Opus 5.5,
# Sonnet 5.6, Sonnet 5.5), the recommended default moved from Opus 5.5 to Opus
# 5.6, and the parameter contract changed under Sonnet in a way that breaks
# working code. Read the next paragraph before swapping any Sonnet id.
#
# THE ONE CHANGE MOST LIKELY TO BREAK A CALLER, and it is not visible in any
# ModelConfig field: SONNET 5.6 CANNOT TURN THINKING OFF. Sonnet 5.5 is the
# only model in this catalog whose off switch is a RENAMED one
# — `thinking: {"type": "between_tools"}`, which is why
# `_THINKING_OFF_VIA_BETWEEN_TOOLS` exists as a set of exactly one. Sonnet 5.6
# returns a 400 on it ("thinking.type.between_tools is not supported for this
# model"), as it does on `disabled` and `budget_tokens`, so Sonnet 5.6 is in
# `_THINKING_ON_BY_DEFAULT_LOCKED` WITH THE FABLE LINE AND THE OPUS 5.5-CLASS
# MODELS, not beside its own predecessor. Anyone reading the catalog by family
# resemblance would have put it in the wrong set and told callers to send a
# parameter the model refuses; the note on that set now says so in place.
#   * A SECOND, SILENT HALF OF THE SAME CHANGE: after moving such a route to
#     adaptive thinking at `low` effort, a Sonnet 5.6 response can START with
#     `thinking` blocks, and thinking counts toward `max_tokens`. That breaks
#     thinking-off code with NO API error — a 200 with no text — which is the
#     same failure mode `thinking_disable_param`'s docstring warns about from
#     the other direction.
#   * AND THE EFFORT DEFAULT MOVED THE OTHER WAY FROM LAST TIME: Sonnet 5.5
#     defaults to `high`, Sonnet 5.6 to `medium`. Sonnet 5 to 5.5 held the
#     default steady; this step LOWERS it, so a request that omits `effort`
#     thinks less after the swap. `medium` is now the catalog norm (Opus 5.6,
#     Sonnet 5.6, Opus 5.5, Haiku 5.5), leaving Sonnet 5.5 and the Fable line
#     the only models here still defaulting to `high`.
#
# OPUS 5.6 BRINGS THE ZERO-DATA-RETENTION CONSTRAINT INTO THE OPUS LINE. Until
# today Fable 5.2 was the only model here that required 30-day retention, and
# the Fable 5.1 entry is kept partly so ZDR-contracted organizations have a top
# tier at all. The same now applies one tier down: Opus 5.6 requires 30-day
# retention unless the organization is eligible (400 on the Claude API, 403 on
# Google-managed Google Cloud until data sharing is on), so OPUS 5.5 IS NOW
# LOAD-BEARING FOR THE SAME REASON FABLE 5.1 IS and its entry says so. Sonnet
# 5.6 carries NO such requirement, so a ZDR org's reachable ceiling is Sonnet
# 5.6, not Opus 5.6 — a shape no previous release produced, and one ModelConfig
# still has no field for.
#
# THREE MORE BREAKING CHANGES COMMON TO BOTH MODELS, recorded here once rather
# than argued in both descriptions: structured outputs and strict tool use can
# end with `stop_reason: "schema_enforcement_failed"` instead of matching the
# schema (an ERROR rather than a 200 on Bedrock), so check the stop reason
# before parsing and run no tool call from such a response; most keywords
# outside JSON Schema, `nullable` among them, are a 400; and the
# `output-300k-2026-03-24` batch header has NO EFFECT on either model, so a
# batch request over the standard output cap errors where it worked on the 5.5
# pair. Against that, the strict-tool limit rises from 20 to 256 on both, and
# both bind thinking blocks to the model, the conversation AND the account with
# the history-editing check returning a 400 by default.
#
# NOTHING ELSE MOVED. The other thirteen entries were re-checked against all
# five columns of the pricing table and all thirteen still match, including the
# 0.025x cache-read ratio on the Fable 5.x pair, Haiku 5.5's two prompt-length
# tiers and Sonnet 5's footnote still calling $2/$10 the standard price. No
# context window, output cap or capability flag changed; the current four are
# now Fable 5.2, Opus 5.6, Sonnet 5.6 and Haiku 5.5, all 1M context / 128K max
# output, and the two new models carry the newest reliable knowledge cutoff in
# the file (Oct 2026, against Jun 2026 for Fable 5.2 and Haiku 5.5). THE
# DEPRECATION HISTORY'S MOST RECENT ENTRY IS STILL 2026-11-23 (Opus 4.5,
# retiring January 22, 2027, not carried here) — a new model shipping is not a
# deprecation event, and NOTHING WAS REMOVED: every model this catalog carries
# is still listed Active, Haiku 4.5 included, now SIXTY-SEVEN days past its own
# October 15, 2026 floor with no deprecation date and no retirement date. Opus
# 5.5 and Sonnet 5.5 were NOT removed and must not be: both are listed Active
# with September 2027 floors, both are the server-side refusal fallback for
# their successor, and each is still the only model that can do something its
# successor cannot (ZDR for Opus 5.5, thinking-off for Sonnet 5.5).
#
# THE CODEBASE STILL PINS THE 5.5 PAIR AND THIS AUDIT DID NOT REPOINT IT.
# `server/assistant/configs/` names `claude-sonnet-5.5` and `claude-opus-5.5`
# across the specialist roster, `PLATFORM_AGENT_LLM_MODEL` and
# `GEO_CLAUDE_MODEL`. Those references are to ACTIVE, non-deprecated models and
# are therefore not broken, so nothing here is a dangling reference to fix.
# Moving the production agents to 5.6 is a separate change with real behavioural
# risk — the effort default drops a level, Sonnet 5.6 refuses the thinking-off
# path and responses can open with thinking blocks — and it belongs behind
# evals and the `migrate_system_agent_models` command, not inside a catalog
# refresh on release day.
#
# SOURCING, DECEMBER 21, 2026 (SECOND RUN): unchanged, twelfth consecutive
# first-party audit. platform.claude.com readable; every openai.com host and
# every Google host (ai.google.dev, aistudio.google.com) still fail to resolve,
# so the OpenAI and Google catalogs remain carried on search-result
# corroboration while every number in this file was read off the vendor's page.
# Both were re-checked this run against search and NEITHER NEEDED A CHANGE:
# gpt-6.3-astra (December 11, 2026) is still OpenAI's newest at $8/$40, and
# Gemini Helium (December 18, 2026) is already catalogued in google.py. The
# nearest API date in any of the three files is still January 1, 2027, eleven
# days out, where google.py's 3.8 Flash and 3.6 Flash double.

# THE DECEMBER 28, 2026 AUDIT CHANGED NOTHING IN THIS FILE, and that is the
# expected outcome one week after a release rather than a thin result: the
# December 21 pair (Opus 5.6, Sonnet 5.6) is already catalogued, and every
# number below was re-read off platform.claude.com this run and matched the
# entry it is written into on all five columns, for all fifteen models. No
# price moved, no context window or output cap moved, no capability flag
# changed and no model was added or removed.
#
# WHAT THE WEEK ACTUALLY HELD, recorded so a later audit does not re-derive it:
# Anthropic shipped no model between December 22 and 28. The only first-party
# news in the window is the Claude 3D Builds artifact type and a December 21
# policy post, neither of which is an API model. Anthropic's own newsroom and
# the models overview both still name Opus 5.6 as the model to start with and
# Fable 5.2 as the reach-for tier, exactly as the entries below say.
#
# NOTHING WAS REMOVED AND THE LIFECYCLE TABLE MOVED ONLY BY THE CALENDAR.
# Deprecation history's most recent entry is STILL 2026-11-23 (Opus 4.5,
# retiring January 22, 2027, not carried here), so the December 21 release
# added no deprecation — a new model shipping is not a deprecation event.
# Every model this catalog carries is still listed Active, Haiku 4.5 included,
# now SEVENTY-FOUR days past its own October 15, 2026 floor with no
# deprecation date and no retirement date. That floor is the long-running
# example this file uses for "a retirement floor is not a date at all"; it
# lapsed in October, it is not news this week, and it is still not grounds to
# delete the entry. Anthropic commits to 60 days' notice before retiring a
# publicly released model, so the earliest real retirement remains roughly 60
# days after a notice that has not been sent. Opus 5.5 and Sonnet 5.5 were NOT
# removed and must not be: both are Active with September 2027 floors, both are
# the server-side refusal fallback for their successor, and each is still the
# only model that can do something its successor cannot (ZDR for Opus 5.5,
# thinking-off for Sonnet 5.5). THE ONE REAL DEADLINE THIS CATALOG FACES is
# claude-opus-4-5, retiring JANUARY 22, 2027, twenty-five days out — and it is
# already absent from this file, so there is nothing to do for it.
#
# THE PARAMETER CONTRACT WAS RE-CHECKED AGAINST THE SDK PIN AND IS STILL RIGHT.
# pyproject still pins `anthropic = ">=0.120.2,<0.126.0"`, so the SDK still
# sends API version 2023-06-01 and the per-model `supports_temperature` rule
# below is exactly correct; the deprecations page's parameter table still shows
# temperature/top_p/top_k as REMOVED in version 2026-10-21 only. The warning
# above `_NO_TEMPERATURE_MODELS` therefore stands unchanged and un-acted-on,
# and the three models still declaring supports_temperature=True (Opus 4.6,
# Sonnet 4.6, Haiku 4.5) are still the ones a pin bump would break.
#
# SOURCING, DECEMBER 28, 2026: unchanged, thirteenth consecutive first-party
# audit. platform.claude.com readable (docs.claude.com 302s to it; follow the
# redirect). Every openai.com host (platform, developers, plain) and every
# Google host (ai.google.dev, aistudio.google.com, docs.cloud.google.com) still
# fail to resolve, and both aggregator fallbacks remain gone, so the OpenAI and
# Google catalogs are again carried on search-result corroboration while every
# number in this file was read off the vendor's page. Do not present a
# cross-provider price comparison drawn from all three as equally evidenced.
# THE NEAREST API DATE IN ANY OF THE THREE FILES IS NOW FOUR DAYS OUT:
# January 1, 2027, where google.py's 3.8 Flash and 3.6 Flash both double. The
# audit that runs after that date MUST apply it; this one correctly did not.
# (Since applied in google.py.)

ANTHROPIC_MODELS: Dict[str, ModelConfig] = {
    # Ordered newest-first on purpose: `_resolve_model_name`'s third tier is a
    # SUBSTRING match, and "claude-fable-5" is a substring of every Fable 5.1
    # AND Fable 5.2 identifier. Both must be reached before Fable 5 or a
    # Bedrock/Vertex spelling of either (`anthropic.claude-fable-5-2`,
    # `global.anthropic.claude-fable-5-2`) resolves to Fable 5 and gets Fable
    # 5's capabilities and prices. Fable 5.2 leads the dict for that reason.
    # Note the two newer Fable ids do NOT collide with each other —
    # "claude-fable-5-1" is not a substring of "claude-fable-5-2" — so only
    # their position relative to plain Fable 5 matters.
    #
    # ONE COLLISION THIS ORDERING CREATES, UNREACHABLE TODAY AND WORTH KNOWING:
    # "claude-fable-5-2" is itself a prefix of any DATED Fable 5 snapshot whose
    # date begins with a 2 — `claude-fable-5-20260609` would resolve here to
    # Fable 5.2 and be costed at $8/$40 with $0.20 cache reads instead of
    # $10/$50 with $1.00, a 5x under-report on cached tokens. It is unreachable
    # because Anthropic stopped dating model ids at the 4.6 generation: every
    # Fable and Mythos id on the deprecations page is dateless, and the dated
    # ids that remain (`claude-sonnet-4-5-20250929`,
    # `claude-haiku-4-5-20251001`) all predate the Fable line. So no spelling
    # Anthropic serves can hit it.
    # WHAT WOULD MAKE IT REACHABLE is Anthropic dating a Fable id again, or a
    # caller inventing a dated spelling of one. Neither can be fixed by
    # reordering — any order that puts 5.2 before plain Fable 5 has this
    # property, and putting Fable 5 first breaks the live case instead — so
    # the fix would be anchoring the third tier rather than shuffling the dict.
    # Recorded here so a future audit reads this as a known trade-off rather
    # than rediscovering it as a mispricing. The same collision exists one tier down:
    # "claude-opus-5" is a substring of every Opus 5.5 AND Opus 5.6 identifier,
    # so both are listed above Opus 5, and "claude-sonnet-5" is a substring of
    # every Sonnet 5.5 and Sonnet 5.6 identifier, so both are listed above
    # Sonnet 5. The December 21, 2026 pair does NOT collide with the 5.5 pair —
    # "claude-opus-5-5" is not a substring of "claude-opus-5-6" — so only their
    # position relative to the plain `-5` ids matters, exactly as with the
    # Fable pair above. Getting
    # that order wrong is not cosmetic — it bills the newer model at the older
    # one's rates and tells callers thinking can be disabled with
    # `{"type": "disabled"}` on a model that 400s on it.
    "claude-fable-5.2": ModelConfig(
        model_identifier="claude-fable-5-2",
        name="claude-fable-5.2",
        description="Anthropic's most capable widely released model (released November 9, 2026) but NO LONGER ITS NEWEST — Opus 5.6 and Sonnet 5.6 shipped December 21, 2026, and Anthropic's models overview now says to start on Opus 5.6 and reach for this model when evals on Opus 5.6 at higher effort still fall short. For demanding reasoning and long-horizon agentic work: agent sessions that run for hours, multistep deep research, and analysis carried through to a finished document, spreadsheet or deck. It supersedes Fable 5.1 and is CHEAPER ON ALL FOUR COLUMNS, which is unusual for a top-tier release: $8/$40 against $10/$50, cache reads $0.20 against $0.25, 5-minute cache writes $10 against $12.50, 1-hour writes $16 against $20 — and Anthropic measures output up to 30% faster. Cache reads are 2.5% of input, the cheapest tier here, shared with Fable 5.1 and the Mythos twins; the Opus 5.6 / 5.5 and Sonnet 5.6 / 5.5 quartet reads at 5% and the rest of the line at 10%. Always-on adaptive thinking that CANNOT be disabled (default effort high — the only current model that does not default to medium), structured outputs, 1M context window, 128K max output, Jun 2026 cutoff. Forced tool use (`tool_choice` of `any` or `tool`) returns a 400, so structured output must go through the native path, never the forced-`json_tool` fallback. Omit `temperature`, `top_p` and `top_k`. Fast mode runs at $16/$80 and is first-party plus both Google Cloud routes and Microsoft Foundry — a wider launch footprint than Opus 5.5 got. A DEPLOYMENT CONSTRAINT IT NOW SHARES WITH CLAUDE OPUS 5.6 AND NO OTHER MODEL HERE: it requires 30-day data retention and is NOT available under zero data retention unless Anthropic expressly authorizes it, so a ZDR-contracted org cannot call it at all and must stay on Fable 5.1 — and, since December 21, 2026, cannot reach Opus 5.6 either, leaving Sonnet 5.6 the newest model such an org can call. Claude Mythos 5.2 shares its specifications and pricing exactly ($8/$40, cache reads $0.20, 5-minute writes $10, 1-hour writes $16, fast mode $16/$80) but is limited-availability — organizations verified through an Anthropic verification programme such as Cyber Verification — so it is deliberately not catalogued and Fable 5.2 is the top tier reachable with a standard API key. Both were confirmed Active with a November 9, 2027 retirement floor on the deprecations table read November 23, 2026. Retirement not sooner than November 9, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=8.0,
        output_cost_hint=40.0,
        cache_read_cost_hint=0.20,  # 0.025x input — the Fable 5.2 / Mythos 5.2 rate
        cache_write_cost_hint=10.0,  # 1.25x input (5-min TTL); $16 at 1h
    ),
    "claude-fable-5.1": ModelConfig(
        model_identifier="claude-fable-5-1",
        name="claude-fable-5.1",
        description="Legacy — succeeded by Claude Fable 5.2 (November 9, 2026), which is both stronger and cheaper on every column ($8/$40 against the $10/$50 below, cache reads $0.20 against $0.25, cache writes $10 against $12.50), so new work belongs there and this is kept for pinned workloads only. Released September 1, 2026 for demanding reasoning, long-horizon agentic coding, multistep research, and document/spreadsheet/slide work. IT IS STILL THE RIGHT TARGET FOR ONE THING FABLE 5.2 CANNOT DO: run under zero data retention. Fable 5.2 requires 30-day retention unless Anthropic expressly authorizes otherwise, so a ZDR-contracted organization has to stay here — that, not capability or price, is the reason this entry is not merely historical. Cache reads are 2.5% of input ($0.25 vs Fable 5's $1.00), a tier it shares with Fable 5.2 and the Mythos twins; the Opus 5.6 / 5.5 and Sonnet 5.6 / 5.5 quartet reads at 5% and the rest of the line at 10%. Always-on adaptive thinking (default effort high), structured outputs, 1M context window. Forced tool use is NOT supported: it returns an error, so structured output must go through the native path, never the forced-`json_tool` fallback. Claude Mythos 5.1 shares its specifications and pricing ($10/$50, cache reads $0.25) but is limited-availability — reachable only by organizations verified through an Anthropic verification programme such as Cyber Verification — so it is deliberately not catalogued here, for the same reason as Mythos 5, Mythos 5.2 and the gated OpenAI and Google models: it would fail for every key this catalog serves. Retirement not sooner than September 1, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=10.0,
        output_cost_hint=50.0,
        cache_read_cost_hint=0.25,  # 0.025x input — the Fable 5.1 / Mythos 5.1 rate
        cache_write_cost_hint=12.5,  # 1.25x input (5-min TTL); $20 at 1h
    ),
    "claude-fable-5": ModelConfig(
        model_identifier="claude-fable-5",
        name="claude-fable-5",
        description="Legacy — two generations behind: Fable 5.1 (September 1, 2026) matched its specifications and per-token price while billing cache reads at a quarter of the rate, and Fable 5.2 (November 9, 2026) is now cheaper than both ($8/$40, cache reads $0.20), so new work belongs on 5.2 and this is kept for pinned workloads only. Generally available since June 9, 2026 (API access was briefly suspended June 12–July 1, 2026 under a US export-control directive and has since been restored). Always-on adaptive thinking, structured outputs, 1M context window. Retirement not sooner than June 9, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=10.0,
        output_cost_hint=50.0,
        cache_read_cost_hint=1.0,  # 0.1x input
        cache_write_cost_hint=12.5,  # 1.25x input (5-min TTL)
    ),
    "claude-opus-5.6": ModelConfig(
        model_identifier="claude-opus-5-6",
        name="claude-opus-5.6",
        description="Anthropic's newest Opus (released December 21, 2026) and the model its models overview now names as the one to start with for most workloads, built for long-running agentic coding and knowledge work: multihour autonomous coding agents, large-scale refactoring, complex systems engineering, vision-heavy workflows and computer use. It succeeds Opus 5.5 AT IDENTICAL PRICES ON ALL FIVE COLUMNS — $4/$20, cache reads $0.20 (0.05x input), 5-minute cache writes $5, 1-hour writes $8 — so unlike the Fable 5.1-to-5.2 step this is a capability upgrade at no per-token cost. What can still raise cost per task is behavioural, not a rate: with search or document tools it reads MORE than Opus 5.5, sometimes more than the task needs. Reliable knowledge cutoff is Oct 2026, four months later than Fable 5.2 and Haiku 5.5 (Jun 2026) and the newest in this catalog, shared only with Sonnet 5.6. Always-on adaptive thinking that CANNOT be turned off by any spelling: `thinking: {\"type\": \"disabled\"}`, `{\"type\": \"between_tools\"}` and manual `budget_tokens` are each a 400 at every effort level. Default effort `medium`, all five levels, but RECALIBRATED — a level does not buy the same amount of thinking it did on Opus 5.5, so an effort sweep does not carry over. Forced tool use (`tool_choice` of `any` or `tool`) returns a 400, so structured output must go through the native path, never the forced-`json_tool` fallback. Omit `temperature`, `top_p` and `top_k`. 1M context window, 128K max output. ONE DEPLOYMENT CONSTRAINT IT SHARES WITH FABLE 5.2 AND NO OTHER OPUS: it requires 30-day data retention and is NOT available under zero data retention unless the organization is eligible — a non-conforming request is a 400 on the Claude API and a 403 on Google-managed Google Cloud until data sharing is on — so a ZDR-contracted org cannot call it and must stay on Opus 5.5. That, not price or capability, is why the Opus 5.5 entry below is not merely historical. THREE BREAKING CHANGES FROM OPUS 5.5 THAT NO FIELD HERE CAN HOLD: structured outputs and strict tool use can now end with `stop_reason: \"schema_enforcement_failed\"` instead of matching the schema, so check the stop reason before parsing and run no tool call from such a response (Bedrock returns an error instead); most keywords outside JSON Schema, `nullable` among them, are a 400; and the `output-300k-2026-03-24` batch header has NO EFFECT here, so a batch request over the standard output cap errors where it succeeded on Opus 5.5. The strict-tool limit rises from 20 to 256. Thinking blocks are bound to the model, the conversation AND the account, and the history-editing check returns a 400 by default, so keep histories append-only and replay each conversation through the account that produced it; no earlier model reads its blocks, though it reads those from Sonnet 5.6, Fable 5.2, Mythos 5.2 and Opus 5.5. Fast mode is priced at $8/$40 but is NOT available everywhere — the pricing page attaches those rates to Claude Models on Google Cloud (Anthropic managed), and `speed: \"fast\"` returns an error wherever it is unavailable, so check availability before sending it. Retirement not sooner than December 21, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=4.0,
        output_cost_hint=20.0,
        cache_read_cost_hint=0.20,  # 0.05x input — same as Opus 5.5
        cache_write_cost_hint=5.0,  # 1.25x input (5-min TTL); $8 at 1h
    ),
    "claude-opus-5.5": ModelConfig(
        model_identifier="claude-opus-5-5",
        name="claude-opus-5.5",
        description="Legacy — succeeded by Claude Opus 5.6 (December 21, 2026), which is stronger AT IDENTICAL PRICES on all five columns ($4/$20, cache reads $0.20, cache writes $5/$8), so new work belongs there. IT IS STILL THE RIGHT TARGET FOR ONE THING OPUS 5.6 CANNOT DO: run under zero data retention. Opus 5.6 requires 30-day retention unless the organization is eligible, so a ZDR-contracted org has to stay here — that, not capability or price, is why this entry is not merely historical. It is also the model Opus 5.6 falls back to on a refusal. Released September 22, 2026 and built for long-running agentic coding and knowledge work. Undercuts Opus 5 on price ($4/$20 vs $5/$25) while beating it, and reads cached tokens at 5% of input ($0.20 vs $0.50 per 1M). Sonnet 5.5 joined it at 5% when Anthropic cut that model's cache reads on October 7, 2026, and the December 21, 2026 pair inherited the same rates, so the 5% tier is now Opus 5.6, Opus 5.5, Sonnet 5.6 and Sonnet 5.5; the rest of the line reads at 10% — Fable 5 included, since only the Fable and Mythos 5.1 and 5.2 pairs are cheaper at 2.5%. Note that Fable 5.2's reads land at the SAME $0.20 per 1M as this model even though its input costs twice as much ($8 against $4): a lower ratio on a higher base, so neither model's cache reads are cheaper than the other's in absolute terms. Always-on adaptive thinking that CANNOT be disabled: `thinking: {\"type\": \"disabled\"}` is a 400 at every effort level, unlike Opus 5 where it is rejected only at xhigh/max. Default effort is `medium`, not `high` — a request that omits `effort` runs one level lower than it did on Opus 5. Forced tool use is NOT supported (it returns an error), so structured output must go through the native path, never the forced-`json_tool` fallback. All five effort levels, structured outputs, 1M context window, 128K max output. Fast mode runs at $8/$40. The first of the Claude 5.5 family, which is complete and catalogued in full here: Sonnet 5.5 shipped September 28, 2026 and Haiku 5.5 on October 7, 2026. Its `medium` effort default, unusual when it shipped, is now the catalog norm: Haiku 5.5, Opus 5.6 and Sonnet 5.6 all default to medium, leaving Sonnet 5.5 and the Fable line the only models here that still default to high. Retirement not sooner than September 22, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=4.0,
        output_cost_hint=20.0,
        cache_read_cost_hint=0.20,  # 0.05x input — the Opus 5.6 / 5.5 rate
        cache_write_cost_hint=5.0,  # 1.25x input (5-min TTL); $8 at 1h
    ),
    "claude-opus-5": ModelConfig(
        model_identifier="claude-opus-5",
        name="claude-opus-5",
        description="Legacy — succeeded by Claude Opus 5.5 (September 22, 2026), which is both stronger and cheaper ($4/$20 vs $5/$25) and reads cached tokens at 5% of input rather than 10%, so this is kept for pinned workloads only. Released July 24, 2026. Always-on adaptive thinking with an xhigh reasoning-effort mode, a Fast Mode (up to 2.5x faster at 2x the price — $10/$50 per 1M, still research preview; Opus 4.8's equivalent is now deprecated), structured outputs, and a safety fallback that routes to Opus 4.8. Thinking can still be disabled here at effort <= high, which Opus 5.5 rejects outright. 1M context window. Retirement not sooner than July 24, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=5.0,
        output_cost_hint=25.0,
        cache_read_cost_hint=0.5,  # 0.1x input
        cache_write_cost_hint=6.25,  # 1.25x input (5-min TTL)
    ),
    "claude-opus-4.8": ModelConfig(
        model_identifier="claude-opus-4-8",
        name="claude-opus-4.8",
        description="Legacy — succeeded by Claude Opus 5 (July 24, 2026). Powerful reasoning and coding model with adaptive thinking, structured outputs, and fast mode ($10/$50 per 1M — the same premium rate as Opus 5, against Opus 5.5's $8/$40 and Fable 5.2's $16/$80). ITS FAST MODE IS NOW DEPRECATED: Anthropic's pricing page moved it from research preview to deprecated, the only fast-mode tier so marked, so do not build new fast-mode work on this id even though the rate is still published. The model itself remains available and serves as Opus 5's safety fallback. 1M context window. Retirement not sooner than May 28, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=5.0,
        output_cost_hint=25.0,
        cache_read_cost_hint=0.5,  # 0.1x input
        cache_write_cost_hint=6.25,  # 1.25x input (5-min TTL)
    ),
    "claude-opus-4.7": ModelConfig(
        model_identifier="claude-opus-4-7",
        name="claude-opus-4.7",
        description="Legacy — succeeded by Claude Opus 4.8 (May 2026). Strong coding, reasoning, and agentic performance with adaptive thinking. 1M context window. Retirement not sooner than April 16, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=5.0,
        output_cost_hint=25.0,
        cache_read_cost_hint=0.5,  # 0.1x input
        cache_write_cost_hint=6.25,  # 1.25x input (5-min TTL)
    ),
    "claude-opus-4.6": ModelConfig(
        model_identifier="claude-opus-4-6",
        name="claude-opus-4.6",
        description="Legacy — succeeded by Claude Opus 4.7 (April 2026). The oldest model here that still accepts the sampling parameters, and the last before manual extended thinking was removed (it still works but is deprecated). Effort tops out at max — it predates the xhigh level and rejects it. 128K max output tokens, 1M context window. Retirement not sooner than February 5, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=True,
        input_cost_hint=5.0,
        output_cost_hint=25.0,
        cache_read_cost_hint=0.5,  # 0.1x input
        cache_write_cost_hint=6.25,  # 1.25x input (5-min TTL)
    ),
    "claude-sonnet-5.6": ModelConfig(
        model_identifier="claude-sonnet-5-6",
        name="claude-sonnet-5.6",
        description="Anthropic's current Sonnet (released December 21, 2026) and the best combination of speed and intelligence, for well-scoped coding, agent and enterprise workloads: bug fixes, targeted code generation, data analysis, content creation, visual understanding and agentic tool use. It succeeds Sonnet 5.5 AT IDENTICAL PRICES ON ALL FIVE COLUMNS — $2/$10, cache reads $0.10 (0.05x input), 5-minute cache writes $2.50, 1-hour writes $4 — so this is a capability upgrade at no per-token cost. Reliable knowledge cutoff is Oct 2026, the newest in this catalog alongside Opus 5.6 and four months later than Fable 5.2 and Haiku 5.5. Comparative latency is \"Fast\", behind only Haiku 5.5. THE BREAKING CHANGE MOST LIKELY TO BITE AN EXISTING SONNET 5.5 CALLER: thinking can no longer be turned off at all. Sonnet 5.5's replacement switch `thinking: {\"type\": \"between_tools\"}` now returns a 400 (\"thinking.type.between_tools is not supported for this model\"), as do `{\"type\": \"disabled\"}` and manual `budget_tokens`, so a route that depends on one has to move to adaptive thinking at `low` effort rather than swap the id. Sonnet 5.5 is the only model here that ever used the `between_tools` spelling, and with this release it becomes the newest model in the catalog with ANY thinking-off path — the three older ones that still take plain `{\"type\": \"disabled\"}` are Opus 5, Sonnet 5 and, among the current four, Haiku 5.5 (at effort <= high). A SECOND, SILENT CONSEQUENCE OF THAT with no API error: a response can now START with `thinking` blocks and thinking counts toward `max_tokens`, so code written against a thinking-off Sonnet 5.5 can break while every request still returns 200. DEFAULT EFFORT IS `medium`, NOT `high` — the opposite direction from the Sonnet 5 to 5.5 step, so a request that omits `effort` runs one level LOWER than it did on Sonnet 5.5 and must set it explicitly to hold the old behaviour; all five levels, recalibrated. Forced tool use (`tool_choice` of `any` or `tool`) returns a 400, as on Sonnet 5.5, so structured output must go through the native path, never the forced-`json_tool` fallback. Omit `temperature`, `top_p` and `top_k`. 1M context window, 128K max output. Four further breaking changes from Sonnet 5.5: structured outputs and strict tool use can end with `stop_reason: \"schema_enforcement_failed\"` instead of matching the schema, so check the stop reason before parsing (Bedrock errors instead); most keywords outside JSON Schema such as `nullable` are a 400; the `output-300k-2026-03-24` batch header has NO EFFECT, so an over-cap batch request errors; and with the beta advisor tool, naming Claude Sonnet 5.5 as the advisor is now a 400. The strict-tool limit rises from 20 to 256. Thinking blocks are bound to the model, the conversation and the account and the history-editing check is a 400 by default, so keep histories append-only; its blocks carry over only to Opus 5.6, and it reads blocks from Opus 5.5, Opus 5 and Sonnet 5.5. Unlike Opus 5.6 it carries NO data-retention requirement, so a ZDR-contracted organization can call this model but not that one. No fast mode: the pricing page's fast-mode table lists Fable 5.2, Mythos 5.2, Opus 5.6, Opus 5.5 and Opus 5 only. Retirement not sooner than December 21, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        cache_read_cost_hint=0.1,  # 0.05x input — same as Sonnet 5.5
        cache_write_cost_hint=2.5,  # 1.25x input (5-min TTL); $4 at 1h
    ),
    "claude-sonnet-5.5": ModelConfig(
        model_identifier="claude-sonnet-5-5",
        name="claude-sonnet-5.5",
        description="Legacy — succeeded by Claude Sonnet 5.6 (December 21, 2026), which is stronger AT IDENTICAL PRICES on all five columns ($2/$10, cache reads $0.10, cache writes $2.50/$4), so new work belongs there. IT IS STILL THE ONLY SONNET THAT CAN TURN THINKING OFF: `thinking: {\"type\": \"between_tools\"}` works here and is a 400 on Sonnet 5.6, which rejects every thinking-off spelling, so a Sonnet-tier route that needs thinking off stays here rather than swapping the id. It is not the only model in the catalog that can — Opus 5, Sonnet 5 and Haiku 5.5 still take plain `{\"type\": \"disabled\"}` at effort <= high, Haiku 5.5 being the one of those that is still a current model — but it is the only one that uses this spelling and the newest with any off switch at all. It is also the model Sonnet 5.6 falls back to on a \"bio\" or \"cryptanalysis\" refusal. Released September 28, 2026, succeeding Sonnet 5 at the same base rates ($2/$10, cache writes $2.50) and now UNDER it on cache reads: Anthropic cut this model's cache reads from $0.20 to $0.10 per 1M on October 7, 2026 — 0.05x input — a tier it now shares with Opus 5.6, Opus 5.5 and Sonnet 5.6, where Sonnet 5 and every other model here reads at 0.1x and only the Fable line (5.1 and 5.2, with their Mythos twins) is cheaper at 0.025x. It is no longer Anthropic's newest model nor its current Sonnet: Haiku 5.5 shipped October 7, 2026, Claude Fable 5.2 on November 9, 2026, and Claude Opus 5.6 and Claude Sonnet 5.6 on December 21, 2026, which are the current newest. Anthropic measures output more than 30% faster and up to 30% lower cost per task than Sonnet 5, from the speed and from fewer tool calls; strongest on well-scoped everyday work, bug fixes, and polished documents, slides and spreadsheets. Same tokenizer as Sonnet 5, so identical text bills the same token count. Adaptive thinking on by default, DEFAULT EFFORT high (Opus 5.5 defaults to medium, and so do both December 21, 2026 models — so moving to Sonnet 5.6 LOWERS the default a level unless effort is set explicitly), all five effort levels, 1M context window, 128K max output. Three parameter changes from Sonnet 5, each a 400: `thinking: {\"type\": \"disabled\"}` is rejected and replaced by `thinking: {\"type\": \"between_tools\"}`, which is accepted ONLY at low/medium/high effort and takes no other field; manual `budget_tokens` thinking is rejected; and forced tool use (`tool_choice` of `any` or `tool`) is rejected, so structured output must go through the native path rather than the forced-`json_tool` fallback. Effort levels are recalibrated — an effort sweep carried over from Sonnet 5 does not produce the same amount of thinking. Prompt caching needs only a 512-token prefix here, against 1,024 on Sonnet 5. Its thinking blocks are bound to the model, the conversation and the account, so keep histories append-only. On Amazon Bedrock, structured outputs (including strict tool use) are NOT available for this model. Retirement not sooner than September 28, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Must stay True: the tool-based JSON fallback in AnthropicClient forces
        # `tool_choice`, which this model rejects outright.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        # 0.05x input, NOT the 0.1x every non-Fable model outside the
        # Opus 5.6 / 5.5 and Sonnet 5.6 / 5.5 quartet charges:
        # Anthropic cut this from $0.20 to $0.10 on October 7, 2026, the same
        # day Haiku 5.5 shipped. Cache WRITES and the base rates did not move.
        cache_read_cost_hint=0.1,
        cache_write_cost_hint=2.5,  # 1.25x input (5-min TTL); $4 at 1h
    ),
    "claude-sonnet-5": ModelConfig(
        model_identifier="claude-sonnet-5",
        name="claude-sonnet-5",
        description="Legacy — succeeded by Claude Sonnet 5.5 (September 28, 2026), which is stronger and faster at the same base rates and, since the October 7, 2026 cut, HALF the cache-read rate ($0.10 vs the $0.20 below), so this is kept for pinned workloads only. It is still the right target for two things Sonnet 5.5 cannot do: forced tool use (`tool_choice` of `any` or `tool`), and turning thinking off with `thinking: {\"type\": \"disabled\"}` — Sonnet 5.5 400s on both. It is also the server-side fallback Sonnet 5.5 retries \"cyber\" and \"frontier_llm\" refusals onto. Released June 30, 2026, succeeding Sonnet 4.6 and closing much of the gap with Opus 4.8 on reasoning, tool use, and coding. Adaptive thinking is on by default; manual extended thinking and non-default temperature/top_p/top_k are rejected. All five effort levels, 1M context window, 1,024-token minimum cacheable prompt (Sonnet 5.5 needs only 512). $2/$10 per 1M input/output tokens is the standard price — the launch rate was announced as introductory through August 31, 2026, and Anthropic then cancelled the scheduled September 1, 2026 increase to $3/$15, which has passed with the $2/$10 rate standing (re-confirmed on the pricing page at the October 9, 2026 audit, where the footnote still calls $2/$10 the standard price and still records that the increase will not occur, and the rate and footnote both re-read unchanged on October 19, 2026). Retirement not sooner than June 30, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        input_cost_hint=2.0,
        output_cost_hint=10.0,
        cache_read_cost_hint=0.2,  # 0.1x input — Sonnet 5.5 reads at half this
        cache_write_cost_hint=2.5,  # 1.25x input (5-min TTL)
    ),
    "claude-sonnet-4.6": ModelConfig(
        model_identifier="claude-sonnet-4-6",
        name="claude-sonnet-4.6",
        description="Legacy — succeeded by Claude Sonnet 5 (June 2026), which is both stronger and cheaper ($2/$10 vs $3/$15), so this is kept for pinned workloads only. Supports adaptive thinking, structured outputs and the sampling parameters; manual extended thinking still works but is deprecated. Effort tops out at max — it predates the xhigh level and rejects it. 1M context window. Retirement not sooner than February 17, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=True,
        input_cost_hint=3.0,
        output_cost_hint=15.0,
        cache_read_cost_hint=0.3,  # 0.1x input
        cache_write_cost_hint=3.75,  # 1.25x input (5-min TTL)
    ),
    "claude-haiku-5.5": ModelConfig(
        model_identifier="claude-haiku-5-5",
        name="claude-haiku-5.5",
        description="Anthropic's fastest model (released October 7, 2026), for high-volume, latency-sensitive work: classification, routing, extraction, and subagent tasks. It is not Anthropic's newest model — Claude Fable 5.2 shipped November 9, 2026, and Claude Opus 5.6 and Claude Sonnet 5.6 on December 21, 2026 — but it is still the fastest of the current four, two of which — this model and Fable 5.2 — predate the December 21 pair: Anthropic's models overview rates its comparative latency \"Fastest\", against \"Fast\" for Sonnet 5.6 and \"Moderate\" for Fable 5.2 and Opus 5.6. It replaces Haiku 4.5 on every axis at once and the jumps are large — 1M context window against 200K, 128K max output against 64K, adaptive thinking with all five effort levels against extended-thinking-only, and $0.10/$0.50 per 1M against $1/$5, a 10x headline cut. Two corrections to that 10x before costing anything on it: it uses the same newer tokenizer as Claude 4.7 and later, so the same text counts ~30% MORE tokens than on Haiku 4.5 (real saving ~7.7x, not 10x); and ITS PRICES ARE TIERED BY PROMPT LENGTH, the only model in this catalog that is. A request whose prompt exceeds 100,000 tokens pays 5x on every category — $0.50/$2.50 per 1M, cache reads $0.05, 5-minute cache writes $0.625 — and the hints below are the UNDER-100K tier, so a long-prompt workload billed off them is under-charged fivefold (see HAIKU_5_5_LONG_PROMPT_* and `prompt_length_multiplier` below, which is how finance must apply it). Prompt length counts ALL input tokens including cache reads and writes, each request is priced on its own, and crossing the line re-prices the whole request rather than the overage. Default effort is `medium`, which is now the norm — Opus 5.6, Opus 5.5 and Sonnet 5.6 share it, and only Sonnet 5.5 and the Fable line still default to `high`. Parameter changes from Haiku 4.5, each a 400: manual `budget_tokens` thinking is rejected (use adaptive plus effort); `temperature`, `top_p` and `top_k` are rejected at any non-default value, and sending both temperature and top_p is rejected even at defaults; and assistant prefill is rejected even with thinking off. Unlike every other current model — Opus 5.6, Sonnet 5.6, Opus 5.5, Sonnet 5.5 and the Fable line all reject it — forced tool use IS accepted — but a forced call returns no thinking block, so prefer `tool_choice: auto` with the tool named in the prompt. Structured outputs are supported on the Claude API (not on Amazon Bedrock's Messages-API endpoint, which is where Bedrock serves it). Thinking blocks are bound to the model, the conversation AND the account, so keep histories append-only and replay each conversation through the account that produced it. Two things Haiku 4.5 had that this does not: Priority Tier, and a server-side refusal fallback — it runs safety classifiers that can return `stop_reason: \"refusal\"` with nothing to fall back to, so callers must handle that stop reason. Retirement not sooner than October 7, 2027.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=1000000,
        maximum_output_tokens=128000,
        token_param_name="max_tokens",
        supports_temperature=False,
        # The UNDER-100K-prompt tier. Over 100K every rate below is 5x; the
        # multiplier is not expressible in a flat hint, so it lives in
        # `prompt_length_multiplier` and the constants above it.
        input_cost_hint=0.10,
        output_cost_hint=0.50,
        cache_read_cost_hint=0.01,  # 0.1x input
        cache_write_cost_hint=0.125,  # 1.25x input (5-min TTL)
    ),
    "claude-haiku-4.5": ModelConfig(
        model_identifier="claude-haiku-4-5-20251001",
        name="claude-haiku-4.5",
        description="Legacy — succeeded by Claude Haiku 5.5 (October 7, 2026), which beats it on every axis in this config at once: 1M context against 200K, 128K max output against 64K, adaptive thinking with effort against extended-thinking-only, and a tenth the headline price ($0.10/$0.50 against $1/$5). Kept for pinned workloads only, and for the narrow cases where it is still the better fit: it is the last Haiku to accept `temperature`/`top_p`/`top_k`, the last to take manual `budget_tokens` thinking, the last to accept an assistant prefill, the only one with flat (non-prompt-length-tiered) pricing, and the only one with Priority Tier. The only model here on extended thinking only: it rejects adaptive thinking and the effort parameter with a 400. 200K context window. ITS RETIREMENT FLOOR HAS NOW PASSED — \"not sooner than October 15, 2026\" — and the model is still Active, which is the clearest demonstration available that the floor was never a shutdown date. The deprecations table was re-read directly on December 7, 2026 and nothing had changed, FIFTY-THREE days past the floor: this model is still listed Active with no deprecation date and no retirement date, as is every other model in this catalog, and Anthropic gives at least 60 days' notice before retiring a public model, so the earliest it can now retire is roughly 60 days after a notice that still has not been sent. The same read shows what the notice looks like when it does come, on two models this catalog does not carry, and BOTH HAVE NOW ARRIVED AS DATED NOTICES — which is a correction to what the November 30, 2026 audit wrote here. Claude Sonnet 4.5 was Deprecated for a November 30, 2026 retirement and RETIRED ON THAT DATE; the table now shows it Retired, so a dated notice means exactly what it says. Claude Opus 4.5 was described here as \"still Active\" against a passed retirement floor of November 24, 2026 — THAT WAS ALREADY WRONG WHEN IT WAS WRITTEN: Anthropic notified developers on NOVEMBER 23, 2026, the day before the floor, of an Opus 4.5 retirement on JANUARY 22, 2027 with claude-opus-5-5 as the replacement, and the table carries it as Deprecated with that date. The two together are still the whole distinction this entry rests on, and the correction sharpens it rather than weakening it: a DEPRECATION DATE is honoured (Sonnet 4.5, retired on schedule), a RETIREMENT FLOOR is not a date at all — and Opus 4.5 now shows the full sequence, a floor lapsing with nothing attached to it and then a separate real notice ~60 days ahead of the retirement (November 23 to January 22 is 60 days; Sonnet 4.5's was 61). So the floor passing is evidence of NOTHING, in either direction, which is the point. Neither model is carried here, but those two rows are the shape to expect in this one. Do NOT read this model's stale floor as grounds to remove the entry, and do NOT read Opus 4.5's notice as reaching it: they are separate models on separate schedules. Now that a successor exists, expect the notice in the shape of the one Anthropic sent on September 30, 2026 — Sonnet 4.5 deprecated for a November 30, 2026 retirement, 61 days out, replacement claude-sonnet-5-5 — and treat the arrival of a real date, not the passing of this floor, as the signal to drop it. Migration is not a model-id swap: recount tokens (Haiku 5.5's tokenizer emits ~30% more for the same text, so a `max_tokens` tuned here will truncate), drop the sampling parameters and any prefill, and re-cost long prompts against Haiku 5.5's over-100K tier.",
        support_images=True,
        support_files=True,
        support_streaming=True,
        supports_json_mode=True,
        supports_tool_call=True,
        # Native structured outputs are supported on Haiku 4.5 (Claude API and
        # the legacy Bedrock endpoint). This was False here, which silently
        # routed every Haiku 4.5 schema request through the loosened-schema
        # fallback instead of the strict native format.
        supports_structured_outputs=True,
        reasoning=True,
        maximum_context_tokens=200000,
        maximum_output_tokens=64000,
        token_param_name="max_tokens",
        supports_temperature=True,
        input_cost_hint=1.0,
        output_cost_hint=5.0,
        cache_read_cost_hint=0.1,  # 0.1x input
        cache_write_cost_hint=1.25,  # 1.25x input (5-min TTL)
    ),
}


# Claude Haiku 5.5 is priced by PROMPT LENGTH, the only model in this catalog
# that is: a request whose prompt exceeds 100,000 tokens pays 5x on input,
# output, cache reads and cache writes alike. The `*_cost_hint` fields on the
# entry above are the under-threshold tier, so a consumer that bills from them
# alone under-charges every long-prompt request by a factor of five. These
# constants and `prompt_length_multiplier` are the per-request dimension that
# fixes it, and they live beside the catalog for the same reason OpenAI's
# LONG_CONTEXT_PRICING_THRESHOLD does: finance imports them rather than keeping
# a second model list that drifts.
#
# Three details that are easy to get wrong, all from Anthropic's pricing page:
#   * The prompt length is ALL of a request's input tokens, cache reads and
#     cache writes included — not just the uncached ones.
#   * Crossing the line re-prices the WHOLE request, not the overage. There is
#     no blended rate: a 100,001-token prompt pays 5x on its first token too.
#   * Each request is priced on its own. A long request inside a conversation
#     does not re-price the short ones before it, and a request stays at the
#     tier it was billed at.
# Unlike OpenAI's long-context surcharge the ratio is the same (5x) on every
# category, so one multiplier covers input, output and both cache rates.
HAIKU_5_5_LONG_PROMPT_THRESHOLD = 100_000
HAIKU_5_5_LONG_PROMPT_MULTIPLIER = 5.0
_PROMPT_LENGTH_TIERED_MODELS = frozenset({"claude-haiku-5.5"})


def _resolve_model_name(model: str) -> Optional[str]:
    """Resolve any spelling of a model to its key in ``ANTHROPIC_MODELS``.

    One implementation of the match, because every per-model capability lookup
    below needs the same three tiers and a fourth copy of it is how they drift:
    the catalog key (``claude-sonnet-4.6``), the API identifier
    (``claude-sonnet-4-6``), then a substring match so a Bedrock inference
    profile (``us.anthropic.claude-sonnet-4-6``) or a dated snapshot resolves
    too. Returns None for a model this catalog does not know; each caller owns
    what that means, since the safe default differs per capability.
    """
    if not model:
        return None
    if model in ANTHROPIC_MODELS:
        return model
    for name, config in ANTHROPIC_MODELS.items():
        if config.model_identifier == model:
            return name
    model_lower = model.lower()
    for name, config in ANTHROPIC_MODELS.items():
        if name in model_lower or config.model_identifier in model_lower:
            return name
    return None


# Anthropic deprecated `temperature` (and `top_p` / `top_k`) on Claude Opus 4.7
# and later: a non-default value returns HTTP 400 "temperature is deprecated for
# this model". Derived from the model configs rather than restated, so a new
# model declaring supports_temperature=False is excluded automatically — the
# request-time gate is `supports_temperature()` below, and this keeps the
# parameter the UI OFFERS in step with the one the API will actually take.
#
# THIS SET IS PER-MODEL ONLY BECAUSE OF THE SDK PIN, and that is now the whole
# reason it still has members. On API version 2026-10-21 (released October 21,
# 2026) `temperature`, `top_p` and `top_k` are REMOVED OUTRIGHT: every model
# returns a 400 for any of the three, INCLUDING AT THE DEFAULT VALUE, so the
# model-by-model distinction this set draws stops existing and the correct
# behaviour becomes "never send them to anything".
#
# What keeps that from being today's behaviour is the version the SDK sends. An
# Anthropic SDK requests the API version that was current when its major
# version shipped, and pyproject pins `anthropic = ">=0.120.2,<0.126.0"`, which
# is 2023-06-01 — the version under which the per-model rule above is exactly
# right. The first Python SDK on 2026-10-21 is anthropic 2.0.0.
#
# So THE PIN IS LOAD-BEARING FOR THIS FILE, and a bump past it is not a routine
# dependency update: the moment the SDK major moves to 2.x, every model still
# declaring supports_temperature=True (Opus 4.6, Sonnet 4.6, Haiku 4.5) starts
# 400ing on requests this catalog says are fine, because anthropic_client.py
# only pops `temperature` when `supports_temperature()` is False and otherwise
# sends it — including the `temperature = 1` it sets for extended thinking.
# Whoever raises that pin must, in the same change, set supports_temperature
# False on all three and stop the client sending the parameter at all; the
# migration guide offers no replacement knob, and prompting is what Anthropic
# points to instead. Until then leave this set deriving per-model, because
# under 2023-06-01 a blanket drop would silently discard a temperature the
# three older models do still honour.
_NO_TEMPERATURE_MODELS = [
    name for name, config in ANTHROPIC_MODELS.items() if not config.supports_temperature
]


ANTHROPIC_PARAMETERS: list[ParameterConfig] = [
    ParameterConfig(
        field_name="temperature",
        display_name="Temperature",
        description="Amount of randomness injected into the response. Not accepted by Claude Opus 4.7 and later, which reject a non-default value with a 400.",
        parameter_type=ParameterType.NUMBER,
        default_value=0.7,
        min_value=0,
        max_value=1,
        step=0.1,
        unsupported_models=_NO_TEMPERATURE_MODELS,
    ),
    ParameterConfig(
        field_name="max_tokens",
        display_name="Max Tokens",
        description="An upper bound for the number of tokens that can be generated for a completion.",
        parameter_type=ParameterType.NUMBER,
        default_value=4096,
        min_value=1,
        max_value={
            "claude-fable-5.2": 128000,
            "claude-fable-5.1": 128000,
            "claude-fable-5": 128000,
            "claude-opus-5.6": 128000,
            "claude-opus-5.5": 128000,
            "claude-opus-5": 128000,
            "claude-opus-4.8": 128000,
            "claude-opus-4.7": 128000,
            "claude-opus-4.6": 128000,
            "claude-sonnet-5.6": 128000,
            "claude-sonnet-5.5": 128000,
            "claude-sonnet-5": 128000,
            "claude-sonnet-4.6": 128000,
            "claude-haiku-5.5": 128000,
            "claude-haiku-4.5": 64000,
            "default": 8192,
        },
        step=4,
    ),
]


def prompt_length_multiplier(model: str, prompt_tokens: Optional[int] = None) -> float:
    """The factor to scale every `*_cost_hint` by for a request of this size.

    Returns 1.0 for all but Claude Haiku 5.5, whose published prices are tiered
    on prompt length (see HAIKU_5_5_LONG_PROMPT_THRESHOLD above). Callers pass
    the request's TOTAL input tokens — uncached input plus cache reads plus
    cache writes — and multiply input, output, cache-read and cache-write rates
    alike by the result, because the tier re-prices the whole request rather
    than the tokens past the threshold.

    `prompt_tokens=None` (unknown size) returns 1.0 rather than guessing: the
    under-threshold tier is what the hints already say, so an unknown-size
    request bills exactly as it did before this function existed.
    """
    if (_resolve_model_name(model) or "") not in _PROMPT_LENGTH_TIERED_MODELS:
        return 1.0
    if not prompt_tokens or prompt_tokens <= HAIKU_5_5_LONG_PROMPT_THRESHOLD:
        return 1.0
    return HAIKU_5_5_LONG_PROMPT_MULTIPLIER


# Models that reject `thinking: {"type": "enabled", "budget_tokens": N}` with a
# 400. Claude 4.7 and later removed the manual extended-thinking mode entirely;
# Opus 4.6 and Sonnet 4.6 still accept it but Anthropic marks it deprecated
# there, and Haiku 4.5 is extended-thinking ONLY (it 400s on adaptive), so both
# stay out of this set and keep the parameter.
_NO_EXTENDED_THINKING = {
    "claude-fable-5.2",
    "claude-opus-5.6",
    "claude-sonnet-5.6",
    "claude-fable-5.1",
    "claude-fable-5",
    "claude-opus-5.5",
    "claude-opus-5",
    "claude-opus-4.8",
    "claude-opus-4.7",
    "claude-sonnet-5.5",
    "claude-sonnet-5",
    "claude-haiku-5.5",
}

# Models that THINK BY DEFAULT when the request omits `thinking` (adaptive is
# the default, not off) and that accept `thinking: {"type": "disabled"}` at
# effort <= high. The Fable line and Opus 5.5 also think by default but reject
# "disabled" with a 400 at every level, so they live in
# `_THINKING_ON_BY_DEFAULT_LOCKED` below instead; Sonnet 5.5 rejects it too but
# has a REPLACEMENT rather than nothing, so it lives in
# `_THINKING_OFF_VIA_BETWEEN_TOOLS`; Opus 4.8/4.7/4.6 and Sonnet 4.6 default to
# no thinking, so there is nothing to disable.
#
# Haiku 5.5 belongs here and NOT with Haiku 4.5's contract: the Haiku line
# crossed to adaptive thinking at 5.5, so a caller that wants a cheap
# deterministic completion has to send the disable param rather than simply
# omitting `thinking` as it did on 4.5. It carries Opus 5's effort gate too —
# see `_DISABLED_EFFORT_GATED_MODELS`.
_THINKING_ON_BY_DEFAULT_DISABLEABLE = {
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5.5",
}

# Thinks by default, rejects `{"type": "disabled"}` with a 400, and turns
# up-front thinking off through `{"type": "between_tools"}` instead — the
# lowest thinking setting on the model. Kept apart from the two sets around it
# because it is neither: the off switch exists, but it is spelled differently
# and it is gated on effort the opposite way round from Opus 5. `between_tools`
# is accepted at low/medium/high and 400s at xhigh/max, and it takes NO other
# field — `display`, `budget_tokens` or `block_binding` alongside it is also a
# 400 — so the value returned below has to stay a bare one-key dict.
_THINKING_OFF_VIA_BETWEEN_TOOLS = {
    "claude-sonnet-5.5",
}

# The effort levels at which `between_tools` itself is refused. The same pair
# of levels gates "disabled" on Opus 5, by a different mechanism: there the
# request succeeds and the model keeps thinking, here the request fails
# outright unless the caller falls back to adaptive thinking.
_BETWEEN_TOOLS_REJECTED_AT_EFFORT = frozenset({"xhigh", "max"})

# Thinks by default AND refuses to be turned off. Spelled as a set rather than
# a name compared inline in `thinks_by_default`, because that comparison was
# `name == "claude-fable-5"` and silently answered False for Fable 5.1 — a
# model with exactly the same behaviour. A caller told thinking is off budgets
# `max_tokens` for text alone and gets `stop_reason=max_tokens` with no text.
# Opus 5.5 belongs here and NOT in the effort-gated set below: Anthropic
# documents `thinking: {"type": "disabled"}` as a 400 on it at every effort
# level, where Opus 5 rejects it only at xhigh/max. Fable 5.2 joined on
# November 16, 2026 for the same reason as the rest of the Fable line: its
# model page states adaptive thinking is always on and cannot be turned off.
# SONNET 5.6 IS THE ONE THAT MOVED TIER, and it is the trap in this release:
# Sonnet 5.5 sits in `_THINKING_OFF_VIA_BETWEEN_TOOLS` because it HAS an off
# switch, just a differently spelled one. Sonnet 5.6 has none —
# `between_tools` returns a 400 ("thinking.type.between_tools is not supported
# for this model") exactly as `disabled` does — so it belongs here and NOT
# beside its predecessor. Carrying it over by analogy with Sonnet 5.5 would
# have told callers to send a parameter the model refuses.
# EVERY new Fable or Opus 5.5-class model has to be added here by hand — the
# set cannot be derived from ModelConfig, which has no always-on-thinking
# field, so a model omitted from it is silently told thinking can be
# disabled and returns no text.
_THINKING_ON_BY_DEFAULT_LOCKED = {
    "claude-fable-5.2",
    "claude-fable-5.1",
    "claude-fable-5",
    "claude-opus-5.6",
    "claude-opus-5.5",
    "claude-sonnet-5.6",
}


# `output_config.effort` — the GA knob that scales adaptive thinking (and overall
# token spend) on the models that think by default. `budget_tokens` is rejected
# on Sonnet 5 / Opus 5.5 / Opus 5 / 4.7 / 4.8 / Fable 5 / Fable 5.1, so this is
# the ONLY way to bound their deliberation short of disabling thinking (which is
# discouraged: with thinking off these models sometimes write a tool call into
# visible text, and Opus 5.5 and the Fable line refuse it outright).
# Haiku 4.5 and older models 400 on the parameter; Haiku 5.5 does not — it
# takes all five levels and defaults to `medium`.
#
# Note the DEFAULT differs, and the December 21, 2026 release moved the
# majority: Opus 5.6, Sonnet 5.6, Opus 5.5 and Haiku 5.5 default to `medium`,
# and only Sonnet 5.5 and the Fable line still default to `high`. Sonnet 5.6
# therefore runs a level LOWER than Sonnet 5.5 on a request that omits effort,
# the opposite direction from the Sonnet 5 to 5.5 step. A request that omits
# effort therefore runs one level lower on Opus 5.5 than the same request did on
# Opus 5, and at the same level on Sonnet 5.5 as it did on Sonnet 5. Sonnet 5.5
# has however RECALIBRATED what each level spends, so an effort sweep tuned on
# Sonnet 5 does not carry over unchanged.
#
# Haiku 4.5 is now the ONLY model in this catalog that 400s on the parameter;
# Haiku 5.5 accepts all five levels, so "the Haiku tier cannot take effort" has
# stopped being true of the tier and is true only of the older model in it.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# The levels are NOT uniform across the models that accept the parameter, so a
# single flat tuple is not the contract: `xhigh` is a newer level, and Opus 4.6
# / Sonnet 4.6 support `max` but return a 400 on `xhigh`. This map is the wire
# contract per model; EFFORT_LEVELS above stays the validation vocabulary a
# caller may configure, so one config survives a model swap and the per-model
# projection happens at request time (see `effort_levels`).
_EFFORT_LEVELS_BY_MODEL: Dict[str, tuple] = {
    "claude-fable-5.2": EFFORT_LEVELS,
    "claude-opus-5.6": EFFORT_LEVELS,
    "claude-sonnet-5.6": EFFORT_LEVELS,
    "claude-fable-5.1": EFFORT_LEVELS,
    "claude-fable-5": EFFORT_LEVELS,
    "claude-opus-5.5": EFFORT_LEVELS,
    "claude-opus-5": EFFORT_LEVELS,
    "claude-opus-4.8": EFFORT_LEVELS,
    "claude-opus-4.7": EFFORT_LEVELS,
    "claude-sonnet-5.5": EFFORT_LEVELS,
    "claude-sonnet-5": EFFORT_LEVELS,
    "claude-haiku-5.5": EFFORT_LEVELS,
    "claude-opus-4.6": ("low", "medium", "high", "max"),
    "claude-sonnet-4.6": ("low", "medium", "high", "max"),
}

# Models that reject `thinking: {"type": "disabled"}` once effort is `xhigh` or
# `max` — the combination is a 400, enforced per request. Opus 5 and Haiku 5.5
# land here: Sonnet 5 predates the restriction and accepts "disabled" at every
# level, and Opus 5.5 went further and rejects it at every level, so it is in
# `_THINKING_ON_BY_DEFAULT_LOCKED` instead and never reaches this gate.
_DISABLED_REJECTED_AT_EFFORT = frozenset({"xhigh", "max"})
_DISABLED_EFFORT_GATED_MODELS = frozenset({"claude-opus-5", "claude-haiku-5.5"})


def effort_levels(model: str) -> tuple:
    """The `output_config.effort` values `model` accepts, or `()` if none."""
    return _EFFORT_LEVELS_BY_MODEL.get(_resolve_model_name(model) or "", ())


def supports_effort(model: str) -> bool:
    """True when `model` accepts `output_config: {"effort": ...}`."""
    return bool(effort_levels(model))


def thinks_by_default(model: str) -> bool:
    """True when `model` runs adaptive thinking unless the request disables it.

    A superset of `_THINKING_ON_BY_DEFAULT_DISABLEABLE`: the Fable models think
    by default but reject `thinking: {"type": "disabled"}`, so there are models
    where thinking is on and cannot be turned off, and Sonnet 5.5 thinks by
    default but spells the off switch `between_tools`. Callers that budget
    `max_tokens` for text alone need this to know when the budget is shared.
    """
    name = _resolve_model_name(model) or ""
    return (
        name in _THINKING_ON_BY_DEFAULT_DISABLEABLE
        or name in _THINKING_ON_BY_DEFAULT_LOCKED
        or name in _THINKING_OFF_VIA_BETWEEN_TOOLS
    )


def thinking_disable_param(
    model: str, effort: Optional[str] = None
) -> Optional[Dict[str, str]]:
    """The `thinking` request value that turns thinking OFF for `model`, or None.

    Callers that want a short, deterministic, cheap completion (a compaction
    handoff note, a title, a classifier) must pass this explicitly on the
    thinking-by-default models: otherwise adaptive thinking runs first and
    `max_tokens` — a hard cap on thinking PLUS text — can be consumed entirely
    by the thinking block, returning `stop_reason=max_tokens` with no text at
    all. The VALUE is per-model, not a constant: Sonnet 5.5 renamed the setting
    to `{"type": "between_tools"}` and 400s on "disabled", so a caller that
    hard-codes either spelling is wrong on part of the catalog. Returns None
    where nothing needs sending (defaults to off), where the API would reject
    every off switch outright (the Fable models, Opus 5.5, and BOTH December 21,
    2026 models — Sonnet 5.6 included, which unlike Sonnet 5.5 has no
    `between_tools` path and 400s on it), or where the model
    rejects the one it has at the effort level this request carries (Opus 5 and
    Sonnet 5.5 at `xhigh` / `max`) — hence `effort`: the answer depends on the
    whole request, not the model alone, and returning the parameter without it
    is a guaranteed 400.
    """
    name = _resolve_model_name(model)
    if name in _THINKING_OFF_VIA_BETWEEN_TOOLS:
        if (effort or "").lower() in _BETWEEN_TOOLS_REJECTED_AT_EFFORT:
            return None
        return {"type": "between_tools"}
    if name not in _THINKING_ON_BY_DEFAULT_DISABLEABLE:
        return None
    if (
        name in _DISABLED_EFFORT_GATED_MODELS
        and (effort or "").lower() in _DISABLED_REJECTED_AT_EFFORT
    ):
        return None
    return {"type": "disabled"}


def _get_thinking_models() -> list[str]:
    """Get list of models that support extended thinking.

    Opus 4.7 uses adaptive thinking (always-on) instead of the explicit
    extended-thinking API parameter, so it is excluded here.
    """
    return [
        name
        for name, config in ANTHROPIC_MODELS.items()
        if config.reasoning and name not in _NO_EXTENDED_THINKING
    ]


# Add thinking_enabled parameter with dynamically derived supported models
ANTHROPIC_PARAMETERS.append(
    ParameterConfig(
        field_name="thinking_enabled",
        display_name="Extended Thinking",
        description="Enable extended thinking mode for deeper reasoning.",
        parameter_type=ParameterType.BOOLEAN,
        default_value=False,
        supported_models=_get_thinking_models(),
    )
)


def supports_structured_outputs(model: str) -> bool:
    """Check if model supports native structured outputs.

    Checks the model's supports_structured_outputs field from ANTHROPIC_MODELS.

    Args:
        model: The model identifier (can be full identifier or alias)

    Returns:
        True if model supports native structured outputs
    """
    name = _resolve_model_name(model)
    if name is None:
        return False
    return ANTHROPIC_MODELS[name].supports_structured_outputs


def supports_thinking(model: str) -> bool:
    """Check if model supports the explicit extended-thinking API parameter.

    Opus 4.7 uses adaptive thinking (always-on) and does NOT accept the
    ``thinking`` request parameter, so this returns False for it.

    Args:
        model: The model identifier

    Returns:
        True if model supports the extended-thinking parameter
    """

    name = _resolve_model_name(model)
    if name is None:
        return False
    return ANTHROPIC_MODELS[name].reasoning and name not in _NO_EXTENDED_THINKING


def supports_temperature(model: str) -> bool:
    """Check whether a model accepts the `temperature` request parameter.

    Anthropic deprecated `temperature` for Opus 4.7 (and likely future models);
    sending it returns HTTP 400 `"temperature is deprecated for this model"`.
    Callers should omit `temperature` from the request_params when this is
    False.

    Args:
        model: The model identifier (alias or full identifier).

    Returns:
        True when the model accepts `temperature`. Defaults to True for
        unknown models so behavior matches the previous implicit default.
    """
    name = _resolve_model_name(model)
    if name is None:
        return True
    return ANTHROPIC_MODELS[name].supports_temperature


def supports_native_mcp(model: str) -> bool:
    """Check if model supports native MCP via the beta API.

    Native MCP allows the Anthropic API to connect directly to MCP servers
    and execute tools server-side, rather than requiring client-side handling.

    All Claude models support native MCP via the mcp-client beta (see AnthropicClient.MCP_CONNECTOR_BETA).

    Args:
        model: The model identifier

    Returns:
        True if model supports native MCP (all Claude models do)
    """
    # All Claude models support native MCP via beta API
    if _resolve_model_name(model) is not None:
        return True

    # An unknown model is still a Claude model if it is named like one.
    return "claude" in (model or "").lower()
