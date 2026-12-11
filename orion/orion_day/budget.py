"""Build the model's view of the day within a token budget. Deterministic.

Full text, in this order: curiosity runs (with their outcomes), self-sense
answers, readings and reading journals, dreams (narratives and offered
hypotheses), the chat and GitHub compactor digests, the world-pulse digest, and
visual reverie captions. Reveries (text thoughts, ~450k chars a day) are the one
section that is always condensed: chain themes plus the most salient distinct,
non-hollow thoughts that fit what is left.

If the full-text sections alone overrun their share, each long body is clipped to
one shared cap (the largest cap that fits -- "water filling"), and the clip is
marked in place and counted. The material itself is never touched: the email
shows everything.

Every item is rendered with a bracketed reference (``[curiosity:<run_id>]``,
``[reading:<seed_id>]`` ...). ``included_refs`` lists them, and the grounding eval
checks every one resolves to a material item.

Token counts are an estimate (``chars / CHARS_PER_TOKEN``), conservative for Qwen
tokenizers on English prose; the agent lane has a 131k-token context, and the
default 70k budget leaves room for the prompt frame, the note (carry-forward
input) and the completion.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from orion.schemas.orion_day import (
    OrionDayCondensationV1,
    OrionDayCorrectionV1,
    OrionDayLlmViewV1,
    OrionDayMaterialV1,
    ReadingItemV1,
    ReverieThoughtV1,
)

DEFAULT_BUDGET_TOKENS = 70_000
CHARS_PER_TOKEN = 3.5
# Reveries get at most this many tokens, and never more than what the full-text sections leave.
REVERIE_MAX_TOKENS = 12_000
# The full-text sections may use the budget minus this reserve before clipping starts,
# so a heavy day still shows some reverie texture.
REVERIE_RESERVE_TOKENS = 4_000
REVERIE_MAX_THOUGHTS = 80
REVERIE_THEME_SHARE = 0.25
# Reverie thoughts within one chain, and across chains on one theme, often open with the same
# sentence (live 2026-09-29: "The coalition is fixated on the unresolved prediction error from
# the intake pipeline, which persists despite full mapping." x3 at 06:45). One per chain, and a
# normalized-prefix dedupe across chains.
DEDUPE_PREFIX_CHARS = 100
REVERIE_PER_CHAIN = 1
REVERIE_FRAME_CHARS = 400
MIN_CLIP_CHARS = 400

_REF_RE = re.compile(r"\[((?:rb|curiosity|curiosity_failed|self_sense|reading|reading_journal|dream|dream_offered|"
                     r"chat_compactor|github_compactor|world_pulse_digest|walkway_day|visual_reverie|reverie|reverie_theme|reverie_question|correction|"
                     r"arc|day|event|juniper_chat|experience|act|dream_day)"
                     r":[^\]\s]+)\]")


REVIEW_HEADING = "## Reviews of changes to my body"
REVIEW_SECTION_CHARS = 2000
REVIEW_LINE_CHARS = 200


def review_lines(material: OrionDayMaterialV1) -> list[str]:
    """One line per body-touching brief.

    A blank impact is a refused claim, ``no impact line written``, or ``no review fence``.
    """
    lines = []
    for r in material.body_change_reviews:
        if r.code_record and r.impact_refused:
            words = "a refused claim"
            if r.refusal_reason:
                words = f"{words} (reason: {r.refusal_reason})"
        elif r.code_record and r.had_fence:
            words = "no impact line written"
        elif r.code_record:
            words = "no review fence"
        else:
            words = " ".join((r.impact or "").split())
        if len(words) > REVIEW_LINE_CHARS:
            words = words[: REVIEW_LINE_CHARS - 1].rstrip() + "…"
        organs = ", ".join(r.organ_ids) if r.organ_ids else "none named"
        if r.organ_ids and r.organ_map == "write":
            organ_label = "Organs (from changed files)"
        elif r.organ_ids and r.organ_map == "prompt":
            organ_label = "Organs (from the map I was shown)"
        else:
            organ_label = "Organs"
        lines.append(f"- [{r.brief_id}] PR #{r.pr_number}: {words}. {organ_label}: {organs}.")
    return lines


def review_section_lines(material: OrionDayMaterialV1) -> list[str]:
    """The heading plus as many lines as fit in about 2,000 characters. Empty when there is nothing to cite."""
    lines = review_lines(material)
    if not lines:
        return []
    out = [REVIEW_HEADING]
    spent = len(REVIEW_HEADING)
    status = material.sources.get("reviews")
    truncated = status is not None and status.truncated
    # Leave room for the cut line. A section that fills 2,000 characters still names the cut.
    limit = REVIEW_SECTION_CHARS - (80 if truncated else 0)
    for line in lines:
        if spent + 1 + len(line) > limit:
            break
        out.append(line)
        spent += 1 + len(line)
    if truncated:
        seated = len(out) - 1
        passing = material.body_change_review_passing
        prs = material.body_change_review_prs
        if passing > seated:
            noun = "pull request" if prs == 1 else "pull requests"
            briefs = "brief" if passing == 1 else "briefs"
            note = f"- {seated} of {passing} {briefs} across {prs} {noun}"
        else:
            note = "- more body-touching reviews were written this day than fit here"
        if spent + 1 + len(note) <= REVIEW_SECTION_CHARS:
            out.append(note)
    return out


def extract_refs(text: str) -> list[str]:
    """Every bracketed item reference in ``text``, in order, de-duplicated."""
    seen: dict[str, None] = {}
    for match in _REF_RE.finditer(text or ""):
        seen.setdefault(match.group(1), None)
    return list(seen)


_HEADING_RE = re.compile(r"^(#{1,6})(\s)", flags=re.MULTILINE)


@dataclass
class _Body:
    text: str

    def render(self, cap: int | None) -> str:
        body = (self.text or "").strip()
        if cap is not None and len(body) > cap:
            body = body[:cap].rstrip() + f"\n… [clipped here: {len(body) - cap} more characters in the full record]"
        # A body's own markdown headings sit below the digest's item headings (###).
        return _HEADING_RE.sub(lambda m: "####" + m.group(2), body)


def _fmt_time(value) -> str:
    return value.strftime("%H:%M UTC") if value is not None else "?"


def _yn(value) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def correction_outcome_text(c: OrionDayCorrectionV1) -> str:
    """What became of a correction's named priors so far, in plain words (digest and email)."""
    if not c.prior_ids:
        return "No prior named: context only."
    named = ", ".join(c.prior_ids)
    if c.offered_run_id is None:
        return f"Priors it rested on: {named}. Not yet offered to a curiosity run."
    if c.priors_retested is None:
        return f"Priors it rested on: {named}. Offered to curiosity run {c.offered_run_id}; its outcome is not recorded yet."
    untouched = [p for p in c.prior_ids if p not in c.priors_retested]
    moved = "unknown" if c.priors_moved is None else (", ".join(c.priors_moved) or "none")
    return (f"Priors it rested on: {named}. Curiosity run {c.offered_run_id} re-tested: "
            f"{', '.join(c.priors_retested) or 'none'}; moved: {moved}"
            + (f"; not re-tested: {', '.join(untouched)}." if untouched else "."))


def _correction_parts(c: OrionDayCorrectionV1) -> list:
    evidence = "; ".join(str(e.get("text")) for e in c.evidence if e.get("text")) or "none recorded"
    return [
        f"### [correction:{c.correction_id}] Correction to my letter {c.ref}",
        "I wrote:", _Body(c.claim),
        "What is actually true:", _Body(c.correction),
        f"Evidence: {evidence}.",
        correction_outcome_text(c),
    ]


NOTHING_CHANGED_LINE = "no link accepted; no curiosity run cited this read"
NOT_CHECKED_LINE = "not checked (the findings read failed)"


def reading_change_lines(r: ReadingItemV1, material: OrionDayMaterialV1) -> list[str]:
    """What one read changed, as record-built lines (orion/world_pulse_read/findings.py). Never
    claims "no belief moved" when the belief check could not run: that names the gap instead."""
    findings_src = material.sources.get("reading_findings")
    if not r.findings and findings_src is not None and findings_src.status == "error":
        return [NOT_CHECKED_LINE]
    beliefs = material.sources.get("reading_beliefs")
    gap = (f"beliefs not checked ({beliefs.error})"
           if beliefs is not None and beliefs.status == "error" else None)
    resonance = material.sources.get("reading_resonance")
    if resonance is not None and resonance.status == "error":
        gap = "; ".join(x for x in (gap, f"reading connections not checked ({resonance.error})") if x)
    if r.findings:
        return [f.headline for f in r.findings] + ([gap] if gap else [])
    if gap:
        return [f"no link accepted; {gap}"]
    # Says what was checked: a belief counts only when a curiosity run's own notes cite the read.
    return [NOTHING_CHANGED_LINE]



def curiosity_section(material: OrionDayMaterialV1) -> tuple[str, list] | None:
    """The curiosity section (runs with outcomes and write-ups, then failed runs), or None."""
    runs = []
    for run in material.curiosity_runs:
        head = f"### [curiosity:{run.run_id}] {run.journal_title or 'Curiosity run'} (line: {run.line or 'unknown'}"
        head += f", family: {run.self_question_family})" if run.self_question_family else ")"
        parts: list = [head, f"Finished {_fmt_time(run.completed_at)}. Line continues: {_yn(run.continue_line)}. "
                             f"Reached out: {_yn(run.reach_out)}" + (f" -- {run.reach_out_why}" if run.reach_out_why else "") + "."]
        if run.outcome:
            o = run.outcome
            priors = []
            for p in o.get("per_prior") or []:
                if isinstance(p, dict):
                    priors.append(f"{p.get('prior_id')} {p.get('kind')} {p.get('before')}->{p.get('after')}")
            parts.append(f"Outcome: turn ok {_yn(o.get('turn_ok'))}; tested {o.get('n_tested')}, moved "
                         f"{o.get('n_moved')}, formed {o.get('n_formed')}" + (f"; priors: {'; '.join(priors)}" if priors else "")
                         + (f"; unknown reason: {o.get('unknown_reason')}" if o.get("unknown_reason") else ""))
        if run.self_definition_text:
            parts += ["Self-definition after this run:", _Body(run.self_definition_text)]
        if run.lived_answer_text:
            parts += ["Lived answer after this run:", _Body(run.lived_answer_text)]
        body = run.journal_body or run.finding_text or ""
        if body:
            parts += ["Write-up:", _Body(body)]
        runs.append(parts)
    failed = [[f"- [curiosity_failed:{f.run_id}] {f.workflow} failed {_fmt_time(f.failed_at)}: {f.error or 'no error recorded'}"]
              for f in material.curiosity_failed]
    if not (runs or failed):
        return None
    return (f"## Curiosity ({len(material.curiosity_runs)} runs finished, "
            f"{len(material.curiosity_failed)} failed)", runs + failed)



def _full_text_blocks(material: OrionDayMaterialV1) -> list[tuple[str, list]]:
    """(section heading, [str | _Body, ...]) in render order. _Body parts are clippable."""
    sections: list[tuple[str, list]] = []

    curiosity = curiosity_section(material)
    if curiosity is not None:
        sections.append(curiosity)

    if material.self_sense:
        sections.append(("## Self-sense answers", [[
            f"### [self_sense:{a.run_id or 'na'}:{a.question_key}] {a.question}",
            f"Scores: self-label {a.self_label_score}, grounded-record {a.grounded_record_score}.",
            _Body(a.answer_text),
        ] for a in material.self_sense]))

    readings = [[
        f"### [reading:{r.seed_id}] {r.title or r.url or 'Reading'}",
        f"Source: {r.url or 'unknown'}. Status: {r.reading_status or 'unknown'}."
        + (f" Why I picked it: {r.why_now}" if r.why_now else ""),
        *([f"What the piece says: {r.article_summary}"] if r.article_summary else []),
        "What I learned:" if r.learned else "What I learned: (nothing recorded)",
        *([_Body(r.learned)] if r.learned else []),
        *[f"What it changed: {line}" for line in reading_change_lines(r, material)],
    ] for r in material.readings]
    readings += [[f"### [reading_journal:{j.entry_id}] {j.title or 'Reading journal'}", _Body(j.body)]
                 for j in material.reading_journals]
    if readings:
        sections.append((f"## Readings ({len(material.readings)} readings, "
                         f"{len(material.reading_journals)} reading journals)", readings))

    dreams = [[f"### [dream:{d.id}] {d.tldr or 'Dream'}", *([_Body(d.narrative)] if d.narrative else [])]
              for d in material.dream_narratives]
    # No hypothesis id in the model's view: `dream_hypothesis:<id>` is the dream scorecard's
    # formed_from join key (orion/dream/hypotheses.py), and a prior formed from the letter must
    # never be credited to the blind offer. The material (email) keeps the ids.
    dreams += [[f"### [dream_offered:{i}] {h.claim}", *([_Body(h.why)] if h.why else [])]
               for i, h in enumerate(material.dream_hypotheses, start=1)]
    if dreams:
        sections.append((f"## Dreams ({len(material.dream_narratives)} narratives, "
                         f"{len(material.dream_hypotheses)} hypotheses offered to me)", dreams))

    if material.corrections:
        sections.append(("## Corrections from conversations with Juniper",
                         [_correction_parts(c) for c in material.corrections]))
    if material.chat_compactor is not None:
        c = material.chat_compactor
        sections.append(("## Conversations with Juniper (chat digest)",
                         [[f"### [chat_compactor:{c.entry_id}] {c.title or 'Chat digest'}", _Body(c.body)]]))
    review_bits = review_section_lines(material)
    if len(review_bits) > 1:
        sections.append((review_bits[0], [[line] for line in review_bits[1:]]))
    if material.github_compactor is not None:
        g = material.github_compactor
        sections.append(("## Changes to my code (GitHub digest)",
                         [[f"### [github_compactor:{g.entry_id}] {g.title or 'Repo digest'}", _Body(g.body)]]))
    if material.world_pulse_digest is not None:
        w = material.world_pulse_digest
        lines = [f"[world_pulse_digest:{w.run_id}] {w.title or 'World pulse'} -- {w.executive_summary or ''}".strip()]
        lines += [f"- ({i.category or 'general'}) {i.title}" + (f": {i.summary}" if i.summary and i.summary != i.title else "")
                  for i in w.items]
        sections.append(("## World pulse digest", [lines]))
    if material.walkway_day is not None:
        w = material.walkway_day
        sections.append(("## The street outside (my walkway camera; counts by code, not by me)",
                         [[f"[walkway_day:{w.day.isoformat()}] {w.line}"]]))
    if material.visual_reveries:
        sections.append((f"## Visual reveries ({len(material.visual_reveries)} images)", [[
            f"- [visual_reverie:{v.sha256[:16]}] {_fmt_time(v.created_at)}"
            + (f" theme {v.theme_key}" if v.theme_key else "") + f": {v.description or '(no caption)'}"
        ] for v in material.visual_reveries]))
    return sections


def _render_full(sections: list[tuple[str, list]], cap: int | None) -> str:
    out: list[str] = []
    for heading, items in sections:
        out.append(heading)
        for parts in items:
            out.append("\n".join(p.render(cap) if isinstance(p, _Body) else p for p in parts))
        out.append("")
    return "\n\n".join(out).strip()


def _bodies(sections) -> list[_Body]:
    return [p for _, items in sections for parts in items for p in parts if isinstance(p, _Body)]


def _water_fill_cap(lengths: list[int], allowance: int) -> int:
    """Largest integer cap C with sum(min(len, C)) <= allowance (never below MIN_CLIP_CHARS)."""
    lo, hi = 0, max(lengths, default=0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lengths) <= allowance:
            lo = mid
        else:
            hi = mid - 1
    return max(lo, MIN_CLIP_CHARS)


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())[:DEDUPE_PREFIX_CHARS]


def _render_reveries(material: OrionDayMaterialV1, budget_chars: int, cond: OrionDayCondensationV1) -> str:
    """REPLAY ONLY (with build_llm_view): the retired narration's thoughts and chains, as stored in letter
    rows from before 2026-11-24. New material never carries them."""
    thoughts, chains = material.reverie_thoughts, material.reverie_chains
    cond.reverie_thoughts_total = len(thoughts)
    cond.reverie_chains_total = len(chains)
    if not thoughts and not chains:
        return ""
    themes: dict[str, dict] = defaultdict(lambda: {"chains": 0, "thoughts": 0, "peak": 0.0, "endings": defaultdict(int)})
    for c in chains:
        t = themes[c.theme_key or "unthemed"]
        t["chains"] += 1
        t["thoughts"] += c.thought_count
        t["peak"] = max(t["peak"], float(c.ema_salience or 0.0))
        t["endings"][c.terminal_reason or "unknown"] += 1
    cond.reverie_themes_total = len(themes)
    ordered = sorted(themes.items(), key=lambda kv: (-kv[1]["thoughts"], -kv[1]["chains"], kv[0]))
    theme_budget = int(budget_chars * REVERIE_THEME_SHARE)
    theme_lines: list[str] = []
    used = 0
    for key, t in ordered:
        endings = ", ".join(f"{k} x{v}" for k, v in sorted(t["endings"].items()))
        line = (f"- [reverie_theme:{key}] {t['chains']} chains, {t['thoughts']} thoughts, "
                f"peak salience {t['peak']:.2f}; endings: {endings}")
        if used + len(line) + 1 > theme_budget and theme_lines:
            break
        theme_lines.append(line)
        used += len(line) + 1
    cond.reverie_themes_included = len(theme_lines)

    seen: set[str] = set()
    per_chain: dict[str, int] = defaultdict(int)
    candidates: list[ReverieThoughtV1] = []
    for t in sorted(thoughts, key=lambda t: (-(t.salience or 0.0), t.created_at, t.thought_id)):
        if t.hollow:
            cond.reverie_thoughts_hollow_skipped += 1
            continue
        key = _norm(t.interpretation)
        if not key or key in seen:
            cond.reverie_thoughts_duplicate_skipped += 1
            continue
        if t.chain_id and per_chain[t.chain_id] >= REVERIE_PER_CHAIN:
            cond.reverie_thoughts_chain_capped += 1
            continue
        seen.add(key)
        if t.chain_id:
            per_chain[t.chain_id] += 1
        candidates.append(t)
    thought_budget = budget_chars - used
    chosen: list[tuple[ReverieThoughtV1, str]] = []
    spent = 0
    for t in candidates:
        if len(chosen) >= REVERIE_MAX_THOUGHTS:
            break
        line = f"- [reverie:{t.thought_id[:8]}] {_fmt_time(t.created_at)}, salience {(t.salience or 0.0):.2f}: {t.interpretation.strip()}"
        if t.expectation:
            line += f" (expected: {t.expectation.strip()}" + (f"; verdict: {t.expectation_verdict})" if t.expectation_verdict else ")")
        if spent + len(line) + 1 > thought_budget:
            continue  # a shorter, less salient thought may still fit; order stays deterministic
        chosen.append((t, line))
        spent += len(line) + 1
    cond.reverie_thoughts_included = len(chosen)
    chosen.sort(key=lambda pair: (pair[0].created_at, pair[0].thought_id))
    out = [f"## Reveries (condensed: {len(chosen)} of {len(thoughts)} thoughts shown, "
           f"{len(theme_lines)} of {len(themes)} chain themes)",
           "These are my background reveries, condensed to the most salient distinct thoughts.",
           "### Chain themes", *(theme_lines or ["- (no chains)"]),
           "### Most salient thoughts, in time order", *([line for _, line in chosen] or ["- (none fit)"])]
    return "\n".join(out)


def build_llm_view(
    material: OrionDayMaterialV1,
    *,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    chars_per_token: float = CHARS_PER_TOKEN,
) -> OrionDayLlmViewV1:
    """REPLAY ONLY since 2026-11-12: the old pile, kept as the "old" side of
    ``evals/run_orion_day_input_replay.py``. Production uses ``day_input.render_day_input``;
    do not wire this back in. Retired with the verb in living Prime Part 3."""
    budget_chars = int(budget_tokens * chars_per_token)
    cond = OrionDayCondensationV1()
    header = (f"# My day: {material.letter_date.isoformat()} ({material.timezone}, "
              f"{material.window_start.isoformat()} to {material.window_end.isoformat()})")
    gaps = [f"{name} ({s.error})" for name, s in sorted(material.sources.items()) if s.status == "error"]
    if gaps:
        header += "\n\nSources that could not be read (their sections are missing, not empty): " + "; ".join(gaps)

    if material.temporal_day is not None:
        # Temporal Self patch 4: the closed day as Orion's chronology recorded it. Short (capped at
        # 2,400 chars), never clipped, and counted in the header so the budget below accounts for it.
        header += ("\n\n## My day as my own chronology recorded it (closed day; each line names the record it came from)\n\n"
                   + material.temporal_day.text)

    sections = _full_text_blocks(material)
    bodies = _bodies(sections)
    cond.full_text_items_total = len(bodies)
    full = _render_full(sections, None)
    reserve = min(int(REVERIE_RESERVE_TOKENS * chars_per_token), budget_chars // 4) \
        if (material.reverie_thoughts or material.reverie_chains) else 0
    allowance = budget_chars - len(header) - reserve
    if len(full) > allowance and bodies:
        fixed = len(full) - sum(len(b.text.strip()) for b in bodies)
        # Room for each clipped body's marker line.
        cap = _water_fill_cap([len(b.text.strip()) for b in bodies], max(0, allowance - fixed - 90 * len(bodies)))
        full = _render_full(sections, cap)
        cond.full_text_clip_chars = cap
        cond.full_text_items_clipped = sum(1 for b in bodies if len(b.text.strip()) > cap)

    # The reverie section's own headings and the joins between sections come out of the same budget.
    remaining = budget_chars - len(header) - len(full) - REVERIE_FRAME_CHARS
    reverie_chars = max(0, min(remaining, int(REVERIE_MAX_TOKENS * chars_per_token)))
    reveries = _render_reveries(material, reverie_chars, cond)
    digest = "\n\n".join(part for part in (header, full, reveries) if part).strip()
    return OrionDayLlmViewV1(
        digest_md=digest,
        approx_tokens=math.ceil(len(digest) / chars_per_token),
        budget_tokens=budget_tokens,
        chars_per_token=chars_per_token,
        condensed=cond,
        included_refs=extract_refs(digest),
    )


def material_ref_records(material: OrionDayMaterialV1) -> dict[str, dict[str, Any]]:
    """Every reference a digest may cite, mapped to the stored record it names.

    The one place the ref formats above are spelled out for lookup: ``material_refs`` (grounding)
    and ``orion.orion_day.letter_parts`` (resolving a letter's citations, checking its claims)
    both read it, so a ref the writer was shown always resolves the same way afterwards."""
    def dump(item: Any) -> dict[str, Any]:
        return item.model_dump(mode="json")

    records: dict[str, dict[str, Any]] = {}
    records |= {f"curiosity:{r.run_id}": dump(r) for r in material.curiosity_runs}
    records |= {f"curiosity_failed:{f.run_id}": dump(f) for f in material.curiosity_failed}
    records |= {f"self_sense:{a.run_id or 'na'}:{a.question_key}": dump(a) for a in material.self_sense}
    records |= {f"reading:{r.seed_id}": dump(r) for r in material.readings}
    records |= {f"reading_journal:{j.entry_id}": dump(j) for j in material.reading_journals}
    records |= {f"dream:{d.id}": dump(d) for d in material.dream_narratives}
    records |= {f"dream_offered:{i}": dump(h) for i, h in enumerate(material.dream_hypotheses, start=1)}
    if material.chat_compactor is not None:
        records[f"chat_compactor:{material.chat_compactor.entry_id}"] = dump(material.chat_compactor)
    if material.github_compactor is not None:
        records[f"github_compactor:{material.github_compactor.entry_id}"] = dump(material.github_compactor)
    if material.world_pulse_digest is not None:
        records[f"world_pulse_digest:{material.world_pulse_digest.run_id}"] = dump(material.world_pulse_digest)
    if material.walkway_day is not None:
        records[f"walkway_day:{material.walkway_day.day.isoformat()}"] = dump(material.walkway_day)
    records |= {f"visual_reverie:{v.sha256[:16]}": dump(v) for v in material.visual_reveries}
    records |= {f"reverie:{t.thought_id[:8]}": dump(t) for t in material.reverie_thoughts}  # stored letters only
    records |= {f"reverie_question:{q.question_id[:12]}": dump(q) for q in material.reverie_questions}
    records |= {f"correction:{c.correction_id}": dump(c) for c in material.corrections}
    records |= {f"juniper_chat:{juniper_chat_ref(t.turn_id)}": dump(t) for t in material.juniper_chat}
    if material.temporal_core is not None:
        records |= dict(material.temporal_core.records)  # "arc:" / "event:" / "day:" -> compact row
    if material.temporal_day is not None:
        records |= dict(material.temporal_day.records)  # "arc:<id>" / "day:<id>" -> compact stored row
    for c in material.reverie_chains:
        records.setdefault(f"reverie_theme:{c.theme_key or 'unthemed'}", dump(c))
    if material.dream_day is not None and material.dream_day.status == "produced":  # day-dream Patch 3
        records[f"dream_day:{material.dream_day.day.isoformat()}"] = dump(material.dream_day)
    records |= {r.brief_id: dump(r) for r in material.body_change_reviews}
    if material.organ_roundup is not None:  # integration patch 4: the roundup line that showed each ref
        lines = material.organ_roundup.lines
        for ref in material.organ_roundup.refs:
            line = next((x for x in lines if f"[{ref}]" in x), None)
            if line is not None:
                records.setdefault(ref, {"roundup_day": material.organ_roundup.day.isoformat(), "line": line.strip()})
    return records


def juniper_chat_ref(turn_id: str) -> str:
    """The short id a chat turn is cited by (``[juniper_chat:<first 12 chars>]``)."""
    return turn_id[:12]


_EVENT_REF_RE = re.compile(r"\[event:([^\]\s]+)\]")


def gate_event_refs(text: str, material: OrionDayMaterialV1) -> tuple[str, list[str]]:
    """Remove [event:<id>] refs the temporal core did not show; return (text, removed ids as written)."""
    shown = {r[len("event:"):] for r in (material.temporal_core.records if material.temporal_core else {})
             if r.startswith("event:")}
    removed: list[str] = []

    def _strip(m: re.Match[str]) -> str:
        if m.group(1) in shown:
            return m.group(0)
        removed.append(m.group(1))
        return ""

    return _EVENT_REF_RE.sub(_strip, text or ""), removed


def chronology_citations(material: OrionDayMaterialV1) -> tuple[list[str], dict[str, list[str]]]:
    """Arc ids the writer was shown (closed-day block and temporal core) and the labels that name
    them, for the [arc:] citation gate. One place, so both blocks are gated the same way."""
    shown: list[str] = []
    labels: dict[str, list[str]] = {}
    for block in (material.temporal_day, material.temporal_core):
        if block is None:
            continue
        for ref in block.records:
            if ref.startswith("arc:") and ref[4:] not in shown:
                shown.append(ref[4:])
        for text, ids in block.labels.items():
            merged = labels.setdefault(text, [])
            merged += [i for i in ids if i not in merged]
    return shown, labels


def material_refs(material: OrionDayMaterialV1) -> set[str]:
    """Every reference a digest may legitimately cite for this material (grounding checks)."""
    return set(material_ref_records(material))
