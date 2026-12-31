from __future__ import annotations

import functools
import hashlib
import logging
import math
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from orion.core.contracts.recall import MemoryBundleStatsV1, MemoryBundleV1, MemoryItemV1
from orion.memory.low_info_social import is_low_info_social as _shared_is_low_info_social

try:
    from . import belief_authorship, continuity_authorship
    from .render import render_items
    from .chat_source_tagging import SOMEONE_LABEL
    from .snippet_dedupe import duplicate_orion_reply_assistant, transcript_snippet_user_lean
except ImportError:  # pragma: no cover - fallback when not in package context
    import belief_authorship  # type: ignore
    import continuity_authorship  # type: ignore
    from render import render_items  # type: ignore
    from chat_source_tagging import SOMEONE_LABEL  # type: ignore
    from snippet_dedupe import duplicate_orion_reply_assistant, transcript_snippet_user_lean  # type: ignore

DEFAULT_BACKEND_WEIGHTS = {
    "vector": 1.0,
    "sql_timeline": 0.9,
    "sql_chat": 0.6,
    "rdf_chat": 0.4,
    # falkor_chat is the same content as rdf_chat on a different backend
    # (RECALL_FALKOR_IN_CHAT swaps one in for the other, never both at
    # once) -- same weight, not the generic 0.5 fallback this dict's
    # absence would otherwise produce.
    "falkor_chat": 0.4,
    "rdf": 0.3,
    # Same content as "rdf" on a different backend (RECALL_FALKOR_NEIGHBORHOOD_IN_CHAT
    # swaps one in for the other, never both at once) -- same weight, not the
    # generic 0.5 fallback this dict's absence would otherwise produce (that
    # gap was live-caught in review: a "falkor_neighborhood" candidate would
    # have scored 67% higher than an equivalent "rdf" one for no real reason).
    "falkor_neighborhood": 0.3,
    "cards": 0.0,
    # Unconditional, not query-text-gated (unlike every source above) -- its
    # relevance to a given turn is not about what the user said, so
    # text_similarity_weight contributes near-nothing for this source and
    # backend_weight alone controls its influence. Given an explicit value
    # (same class of gap the falkor_neighborhood comment above already
    # describes: found live 2026-07-24 after RECALL_BUS_SYNAPTIC_ANOMALY_IN_CHAT
    # was flipped on -- this key was absent, so real anomaly fragments were
    # silently scoring at the generic 0.5 fallback instead of a deliberate
    # weight). Set equal to rdf/falkor_neighborhood: a real signal, but a
    # background one that shouldn't outrank query-relevant sql/rdf content.
    "bus_synaptic_anomaly": 0.3,
}
OVERLAP_WEIGHT = 0.15
EXACT_MATCH_WEIGHT = 0.45
RECENCY_WEIGHT = 0.2
TRANSCRIPT_SOURCES = {"sql_chat", "sql_timeline"}
# Chat backends whose candidate id is the chat turn id (sql_chat: correlation_id; falkor_chat:
# turn_id, whose text is read back from the same chat_history_log row by
# sql_chat.fetch_chat_turns_by_id). Fusion keys these by that id, so a second backend cannot
# put the same turn in the bundle twice (Orion r3 on PR #4741, q1).
CHAT_TURN_ID_SOURCES = {"sql_chat", "falkor_chat"}
_PLANNING_PREAMBLE_RE = re.compile(
    r"^\s*(okay,?\s+i\s+need\s+to|okay,?\s+so\s+the\s+user\s+wants|the\s+user\s+wants|i\s+should|need\s+to|let\s+me(?:\s+think)?|check\s+response\s+hazards|looking\s+at\s+the\s+memory\s+digest)\b",
    flags=re.IGNORECASE,
)


def _norm_score(score: Any) -> float:
    try:
        f = float(score)
    except Exception:
        return 0.0
    if math.isnan(f) or math.isinf(f):
        return 0.0
    return max(0.0, min(1.0, f))


def _normalize_whitespace(text: Any) -> str:
    return " ".join(str(text or "").strip().split())


def _extract_transcript_parts(text: str) -> tuple[str, str]:
    if str(text or "").startswith(SOMEONE_LABEL):
        return "", ""  # not a Juniper/Orion pair, whatever they typed: it keeps its own label
    compact = _normalize_whitespace(text)
    exact = re.search(r'ExactUserText:\s*"(.*?)"\s*OrionResponse:\s*"(.*?)"', compact, flags=re.I)
    if exact:
        return exact.group(1).strip(), exact.group(2).strip()
    user = ""
    assistant = ""
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("user:"):
            user = line.split(":", 1)[1].strip()
        elif lowered.startswith("orion:") or lowered.startswith("assistant:"):
            assistant = line.split(":", 1)[1].strip()
    return user, assistant


def _sanitize_transcript_for_recall(snippet: str) -> tuple[str, bool]:
    raw = str(snippet or "")
    user, assistant = _extract_transcript_parts(raw)
    if not assistant:
        return raw, False
    assistant_lines = [line for line in assistant.splitlines()]
    dropped = 0
    while assistant_lines and _PLANNING_PREAMBLE_RE.search((assistant_lines[0] or "").strip()):
        assistant_lines.pop(0)
        dropped += 1
    cleaned_assistant = "\n".join(assistant_lines).strip()
    if not cleaned_assistant:
        return "", dropped > 0
    if user:
        return f'ExactUserText: "{user}" OrionResponse: "{cleaned_assistant}"', dropped > 0
    return f"Orion: {cleaned_assistant}", dropped > 0


def _transcript_fingerprint(text: str) -> str:
    user, assistant = _extract_transcript_parts(text)
    if user or assistant:
        canonical = f"user:{_normalize_whitespace(user).lower()}|orion:{_normalize_whitespace(assistant).lower()}"
    else:
        canonical = _normalize_whitespace(text).lower()
    return hashlib.md5(canonical.encode("utf-8", "ignore")).hexdigest()


def _is_transcript_like(item: Dict[str, Any], snippet: str) -> bool:
    source = str(item.get("source") or "").strip().lower()
    if source in TRANSCRIPT_SOURCES:
        return True
    tags = [str(tag).lower() for tag in (item.get("tags") or []) if tag]
    if any(tag.startswith("chat_timeline") for tag in tags):
        return True
    if source == "vector":
        if "exactusertext:" in snippet.lower() or "orionresponse:" in snippet.lower():
            return True
        if "user:" in snippet.lower() and "orion:" in snippet.lower():
            return True
    return False


def _strong_turn_id(item: Dict[str, Any]) -> str:
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    for key in ("correlation_id", "chat_turn_id", "message_id", "trace_id"):
        value = str(meta.get(key) or "").strip()
        if value:
            return value
    return ""


def _key_for(item: Dict[str, Any]) -> tuple[str, str]:
    uri = str(item.get("uri") or "").strip()
    src_id = str(item.get("id") or "").strip()
    snippet = str(item.get("text") or item.get("snippet") or "")
    source = str(item.get("source") or "").strip().lower()
    if source in CHAT_TURN_ID_SOURCES and src_id:
        return f"turn:{_strong_turn_id(item) or src_id}", "transcript_turn_id"
    transcript_like = _is_transcript_like(item, snippet)
    if transcript_like:
        strong_id = _strong_turn_id(item)
        if strong_id:
            return f"turn:{strong_id}", "transcript_strong_id"
        return f"transcript:{_transcript_fingerprint(snippet)}", "transcript_fingerprint"
    key_src = uri or src_id or hashlib.md5(snippet.encode("utf-8", "ignore")).hexdigest()
    return f"default:{key_src}", "default"


def _token_set(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]{3,}", text.lower()) if tok}


def _materially_same_transcript(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    ta = _token_set(a)
    tb = _token_set(b)
    if len(ta) < 6 or len(tb) < 6:
        return False
    inter = len(ta.intersection(tb))
    union = len(ta.union(tb))
    if union == 0:
        return False
    return (inter / union) >= 0.92


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]{3,}", (text or "").lower())


def _rare_tokens(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9_]{3,}", text or "")
    return [tok for tok in tokens if len(tok) >= 6 or any(ch.isdigit() for ch in tok)]


# Query-side tokenization, memoized per query string. fuse_candidates scores
# every candidate against the same query, and these used to re-tokenize the
# whole query once per candidate (per helper) -- with a 30k-char query and a
# few thousand candidates that was the hot loop. Tokenize once, reuse.
@functools.lru_cache(maxsize=64)
def _query_token_set(query_text: str) -> frozenset[str]:
    return frozenset(_tokenize(query_text))


@functools.lru_cache(maxsize=64)
def _query_rare_tokens_lower(query_text: str) -> tuple[str, ...]:
    return tuple(tok.lower() for tok in _rare_tokens(query_text))


def _overlap_count(query_text: str, snippet: str) -> int:
    if not query_text:
        return 0
    query_tokens = _query_token_set(query_text)
    if not query_tokens:
        return 0
    snippet_tokens = set(_tokenize(snippet))
    return len(query_tokens.intersection(snippet_tokens))


def _exact_match_boost(query_text: str, snippet: str) -> float:
    lowered = (snippet or "").lower()
    for token in _query_rare_tokens_lower(query_text or ""):
        if token in lowered:
            return 1.0
    return 0.0


def _recency_score(ts: Any, *, half_life_hours: float) -> float:
    if ts is None or half_life_hours <= 0:
        return 0.0
    try:
        ts_val = float(ts)
    except Exception:
        return 0.0
    age_hours = max(0.0, (time.time() - ts_val) / 3600.0)
    return max(0.0, min(1.0, 0.5 ** (age_hours / half_life_hours)))


def _backend_weights(profile: Dict[str, Any]) -> Dict[str, float]:
    weights = dict(DEFAULT_BACKEND_WEIGHTS)
    raw = profile.get("backend_weights")
    if raw is None:
        relevance = profile.get("relevance")
        if isinstance(relevance, dict):
            raw = relevance.get("backend_weights")
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                weights[str(key)] = float(value)
            except Exception:
                continue
    return weights


def _relevance_cfg(profile: Dict[str, Any]) -> Dict[str, Any]:
    relevance = profile.get("relevance")
    cfg = relevance if isinstance(relevance, dict) else {}
    return {
        "score_weight": max(0.0, float(cfg.get("score_weight", 0.7))),
        "text_similarity_weight": max(0.0, float(cfg.get("text_similarity_weight", OVERLAP_WEIGHT + EXACT_MATCH_WEIGHT))),
        "recency_weight": max(0.0, float(cfg.get("recency_weight", RECENCY_WEIGHT))),
        "enable_recency": bool(cfg.get("enable_recency", True)),
    }


def _text_similarity_signal(query_text: str, *, overlap: int, exact_boost: float) -> float:
    if not query_text:
        return max(0.0, min(1.0, exact_boost))
    q_tokens = _query_token_set(query_text)
    if not q_tokens:
        return max(0.0, min(1.0, exact_boost))
    overlap_norm = min(1.0, overlap / float(len(q_tokens)))
    return max(0.0, min(1.0, max(overlap_norm, exact_boost)))


def _tag_prefix_boost(tags: List[str], profile: Dict[str, Any]) -> float:
    filters = profile.get("filters")
    if not isinstance(filters, dict):
        return 0.0
    prefixes = filters.get("prefer_tags")
    if not isinstance(prefixes, list):
        return 0.0
    boost = 0.0
    per_match = float(filters.get("prefer_tags_boost", 0.15))
    for tag in tags:
        if any(str(tag).startswith(str(prefix)) for prefix in prefixes):
            boost = max(boost, per_match)
    return boost


def _cards_rail_enabled(profile: Dict[str, Any]) -> bool:
    try:
        w = _backend_weights(profile)
        topk = int(profile.get("cards_top_k", 0) or 0)
        return topk > 0 or float(w.get("cards", 0.0) or 0.0) > 0.0
    except Exception:
        return False


def _candidate_allowed(cand: Dict[str, Any], profile: Dict[str, Any]) -> bool:
    filters = profile.get("filters")
    if not isinstance(filters, dict):
        return True

    source = str(cand.get("source") or "unknown")
    tags = [str(tag) for tag in (cand.get("tags") or []) if tag]

    allowed_sources = filters.get("allowed_sources")
    if isinstance(allowed_sources, list) and allowed_sources:
        allow_set = {str(item) for item in allowed_sources}
        if source not in allow_set:
            if source == "cards" and _cards_rail_enabled(profile):
                pass
            else:
                return False

    excluded_sources = filters.get("exclude_sources")
    if isinstance(excluded_sources, list) and excluded_sources:
        blocked = {str(x) for x in excluded_sources}
        if source in blocked:
            return False

    snippet_text = str(cand.get("text") or cand.get("snippet") or "")
    excluded_snip = filters.get("exclude_snippet_prefixes")
    if isinstance(excluded_snip, list):
        stripped = snippet_text.strip()
        for prefix in excluded_snip:
            if isinstance(prefix, str) and prefix and stripped.startswith(prefix):
                return False

    excluded_needles = filters.get("exclude_snippet_substrings")
    if isinstance(excluded_needles, list):
        blob = snippet_text.lower()
        for needle in excluded_needles:
            if isinstance(needle, str) and needle and needle.lower() in blob:
                return False

    meta = cand.get("meta") if isinstance(cand.get("meta"), dict) else {}
    meta_rules = filters.get("exclude_meta_all_match_any")
    if isinstance(meta_rules, list):
        for rule in meta_rules:
            if not isinstance(rule, dict) or not rule:
                continue
            if all(str(meta.get(k)) == str(v) for k, v in rule.items()):
                return False

    excluded_prefixes = filters.get("exclude_tags_prefixes")
    if isinstance(excluded_prefixes, list):
        for tag in tags:
            if any(tag.startswith(str(prefix)) for prefix in excluded_prefixes):
                return False

    required_any = filters.get("required_tags_any")
    if isinstance(required_any, list) and required_any:
        if not any(tag in {str(item) for item in required_any} for tag in tags):
            return False

    return True


def _turn_effect_boost(cand: Dict[str, Any], profile: Dict[str, Any]) -> float:
    sql_cfg = profile.get("sql")
    if not isinstance(sql_cfg, dict):
        return 0.0
    if not sql_cfg.get("enable_turn_effect_boost"):
        return 0.0
    try:
        delta = float(cand.get("turn_effect_delta") or 0.0)
    except Exception:
        return 0.0
    min_delta = float(sql_cfg.get("turn_effect_min_abs_delta", 0.2))
    if abs(delta) < min_delta:
        return 0.0
    weight = float(sql_cfg.get("turn_effect_boost_weight", 0.35))
    return weight * min(1.0, abs(delta))


def _entity_relatedness_boost(
    cand: Dict[str, Any],
    profile: Dict[str, Any],
    entity_boost_map: Optional[Dict[str, float]],
) -> float:
    """Phase 2 of entity-graph-reasoning (docs/superpowers/specs/
    2026-07-19-recall-entity-graph-reasoning-arc.md). entity_boost_map is
    precomputed once per recall call (worker.py), keyed by turn_id, value
    already clamped to [0,1] Jaccard-derived relevance -- this function is
    just the same additive-boost shape as _tag_prefix_boost/
    _turn_effect_boost, scaled by a profile-configurable weight."""
    if not entity_boost_map:
        return 0.0
    # Scoped to falkor_chat in this first cut: that's the only source whose
    # uri/id is confirmed to reliably BE the real Falkor turn_id (see
    # settings.py's RECALL_ENTITY_RELATEDNESS_BOOST_ENABLED comment).
    if str(cand.get("source") or "") != "falkor_chat":
        return 0.0
    turn_id = str(cand.get("uri") or cand.get("id") or "").strip()
    if not turn_id:
        return 0.0
    raw = entity_boost_map.get(turn_id)
    if not raw:
        return 0.0
    try:
        # Unguarded profile-config coercion is the same bug class Phase 1's
        # review found and fixed for Falkor row data (see
        # falkor_entity_relatedness.py's _safe_graph_query) -- a malformed
        # profile value must not crash composite-score computation for
        # EVERY candidate in the call, not just this feature's own.
        weight = float(profile.get("entity_relatedness_boost_weight", 0.2))
    except (TypeError, ValueError):
        return 0.0
    return weight * min(1.0, max(0.0, float(raw)))


def _denial_patterns() -> List[re.Pattern[str]]:
    return [
        re.compile(r"i\\s+don['’]t\\s+have\\s+(a|any)\\s+(specific\\s+)?memory", re.I),
        re.compile(r"i\\s+don['’]t\\s+recall", re.I),
        re.compile(r"could\\s+you\\s+provide\\s+a\\s+keyword", re.I),
    ]


def _is_low_info_social_candidate(snippet: str) -> bool:
    raw = str(snippet or "")
    if not _normalize_whitespace(raw):
        return True
    user, assistant = _extract_transcript_parts(raw)
    if user or assistant:
        if user and _shared_is_low_info_social(_normalize_whitespace(user)):
            return True
        if assistant and _shared_is_low_info_social(_normalize_whitespace(assistant)):
            return True
    candidate = _normalize_whitespace(f"{user} {assistant}" if (user or assistant) else raw).lower()
    return _shared_is_low_info_social(candidate)


def _render_kwargs(profile: Dict[str, Any], *, diagnostic: bool = False) -> Dict[str, Any]:
    """render_items keyword arguments for a profile: one place, so fusion's render and the
    continuity bound's re-render can never disagree on budgets or the user-only flag."""
    strict_prompt_budget = bool(profile.get("strict_prompt_budget"))
    render_char_budget = int(profile.get("render_char_budget") or 0) or None
    snippet_cap = int(profile.get("max_render_snippet_chars") or 0) or None
    try:
        from .settings import settings as _recall_settings

        budget_indicator = bool(getattr(_recall_settings, "RECALL_RENDER_BUDGET_INDICATOR", True))
    except Exception:
        budget_indicator = True
    return {
        "profile_name": profile.get("profile"),
        "diagnostic": diagnostic,
        "budget_indicator": budget_indicator,
        "render_transcript_user_only": bool(profile.get("render_transcript_user_only")),
        "strict_prompt_budget": strict_prompt_budget,
        "render_char_budget": render_char_budget if strict_prompt_budget else None,
        "max_snippet_chars": snippet_cap if strict_prompt_budget else None,
    }


def fuse_candidates(
    *,
    candidates: Iterable[Dict[str, Any]],
    profile: Dict[str, Any],
    latency_ms: int = 0,
    query_text: str | None = None,
    session_id: str | None = None,
    diagnostic: bool = False,
    browse_mode: bool = False,
    substantive_query: bool = False,
    entity_boost_map: Optional[Dict[str, float]] = None,
) -> Tuple[MemoryBundleV1, List[Dict[str, Any]]]:
    max_per_source = int(profile.get("max_per_source", 3))
    max_total = int(profile.get("max_total_items", 12))
    render_budget = int(profile.get("render_budget_tokens", 256))
    user_only_render = bool(profile.get("render_transcript_user_only"))
    half_life_hours = float(profile.get("time_decay_half_life_hours", 72) or 72)
    weights = _backend_weights(profile)
    rel_cfg = _relevance_cfg(profile)
    query_text = query_text or ""

    seen_keys: Dict[str, Dict[str, Any]] = {}
    transcript_dedupe_count = 0
    per_source: Dict[str, int] = {}
    items: List[MemoryItemV1] = []
    backend_counts: Dict[str, int] = {}
    ranking_debug: List[Dict[str, Any]] = []
    drop_counts: Dict[str, int] = {}
    selected_counts: Dict[str, int] = {}
    novelty_drop_count = 0
    duplicate_orion_reply_drop_count = 0
    contaminated_recall_filtered_count = 0
    contaminated_recall_sanitized_count = 0

    denial_patterns = _denial_patterns()
    for cand in candidates:
        if not _candidate_allowed(cand, profile):
            continue
        source = str(cand.get("source") or "unknown")
        snippet = str(cand.get("text") or cand.get("snippet") or "")
        transcript_like = _is_transcript_like(cand, snippet)
        if transcript_like:
            sanitized_snippet, changed = _sanitize_transcript_for_recall(snippet)
            if changed:
                contaminated_recall_sanitized_count += 1
            if not sanitized_snippet.strip():
                contaminated_recall_filtered_count += 1
                drop_counts["contaminated_recall"] = drop_counts.get("contaminated_recall", 0) + 1
                continue
            snippet = sanitized_snippet
            cand = dict(cand)
            cand["text"] = sanitized_snippet
        # The meta.signal_kind exemption that used to sit here (2026-09-03)
        # existed only for falkor_bus_synaptic_adapter.py's text="" publish-
        # gap fragments; that half of the adapter was retired 2026-11 (PE
        # suite rebuild step 5), so every candidate is judged on its text.
        if substantive_query and _is_low_info_social_candidate(snippet):
            drop_counts["low_info_social"] = drop_counts.get("low_info_social", 0) + 1
            if diagnostic:
                ranking_debug.append(
                    {
                        "id": str(cand.get("id") or ""),
                        "source": source,
                        "rank": None,
                        "selected": False,
                        "composite_score": None,
                        "backend_weight": None,
                        "overlap": None,
                        "exact_boost": None,
                        "text_similarity": None,
                        "recency": None,
                        "drop_reason": "low_info_social",
                        "key_type": None,
                    }
                )
            continue
        backend_counts[source] = backend_counts.get(source, 0) + 1
        key, key_type = _key_for(cand)
        exact_boost = _exact_match_boost(query_text, snippet) if query_text else 0.0
        if query_text and not browse_mode:
            denial_hit = any(pattern.search(snippet) for pattern in denial_patterns)
            if denial_hit and exact_boost <= 0.0:
                continue

        base_score = _norm_score(cand.get("score"))
        overlap = _overlap_count(query_text, snippet)
        recency = _recency_score(cand.get("ts"), half_life_hours=half_life_hours)
        text_similarity = _text_similarity_signal(query_text, overlap=overlap, exact_boost=exact_boost)
        tags = [str(t) for t in (cand.get("tags") or []) if t]
        tag_boost = _tag_prefix_boost(tags, profile)
        turn_effect_boost = _turn_effect_boost(cand, profile)
        entity_relatedness_boost = _entity_relatedness_boost(cand, profile, entity_boost_map)
        backend_weight = float(weights.get(source, 0.5))
        if browse_mode:
            composite = base_score
        else:
            recency_component = recency if rel_cfg["enable_recency"] else 0.0
            composite = backend_weight * (
                (rel_cfg["score_weight"] * base_score)
                + (rel_cfg["text_similarity_weight"] * text_similarity)
                + (rel_cfg["recency_weight"] * recency_component)
            ) + tag_boost + turn_effect_boost + entity_relatedness_boost

        ranked = dict(cand)
        ranked["_relevance"] = {
            "key": key,
            "key_type": key_type,
            "base_score": base_score,
            "overlap": overlap,
            "exact_boost": exact_boost,
            "text_similarity": text_similarity,
            "recency": recency,
            "recency_enabled": rel_cfg["enable_recency"],
            "backend_weight": backend_weight,
            "tag_boost": tag_boost,
            "turn_effect_boost": turn_effect_boost,
            "entity_relatedness_boost": entity_relatedness_boost,
            "composite_score": composite,
        }

        existing = seen_keys.get(key)
        if existing is None or ranked["_relevance"]["composite_score"] > existing["_relevance"]["composite_score"]:
            if existing is not None and str(key_type).startswith("transcript"):
                transcript_dedupe_count += 1
            seen_keys[key] = ranked
        elif str(key_type).startswith("transcript"):
            transcript_dedupe_count += 1

    ranked_candidates = list(seen_keys.values())
    if transcript_dedupe_count:
        logging.getLogger("orion-recall.fusion").info(
            "fusion transcript dedupe collapsed=%s",
            transcript_dedupe_count,
        )
    if browse_mode:
        ranked_candidates.sort(
            key=lambda item: (
                -float(item.get("ts") or 0.0),
                str(item.get("source") or ""),
                str(item.get("id") or item["_relevance"]["key"]),
            )
        )
    else:
        ranked_candidates.sort(
            key=lambda item: (
                -float(item["_relevance"]["composite_score"]),
                -float(item["_relevance"]["base_score"]),
                -float(item["_relevance"]["recency"]),
                str(item.get("source") or ""),
                str(item.get("id") or item["_relevance"]["key"]),
            )
        )

    selected_transcripts: List[str] = []
    selected_orion_assistants: List[str] = []
    for idx, cand in enumerate(ranked_candidates, start=1):
        source = str(cand.get("source") or "unknown")
        drop_reason = ""
        if per_source.get(source, 0) >= max_per_source:
            selected = False
            drop_reason = "max_per_source"
        else:
            selected = len(items) < max_total
            if not selected:
                drop_reason = "max_total_items"

        snippet = str(cand.get("text") or cand.get("snippet") or "")
        transcript_like = _is_transcript_like(cand, snippet)
        transcript_norm = ""
        asst_norm = ""
        if selected and transcript_like:
            user, assistant = _extract_transcript_parts(snippet)
            if user_only_render and user:
                # Only the user's words render here, so two different prompts that drew the
                # same Orion reply are two different lines: dedupe on the prompt alone.
                transcript_norm = _normalize_whitespace(f"user:{user.lower()}")
                assistant = ""
            else:
                transcript_norm = _normalize_whitespace(
                    f"user:{user.lower()}|orion:{assistant.lower()}" if (user or assistant) else snippet.lower()
                )
            asst_norm = _normalize_whitespace(assistant)
            duplicate_transcript = any(_materially_same_transcript(transcript_norm, prev) for prev in selected_transcripts)
            duplicate_orion = False
            if asst_norm and len(asst_norm) >= 20:
                duplicate_orion = any(
                    duplicate_orion_reply_assistant(asst_norm, prev) for prev in selected_orion_assistants
                )
            if duplicate_transcript:
                selected = False
                drop_reason = "transcript_novelty"
                novelty_drop_count += 1
            elif duplicate_orion:
                selected = False
                drop_reason = "duplicate_orion_reply"
                duplicate_orion_reply_drop_count += 1

        if selected:
            composite_score = float(cand["_relevance"]["composite_score"])
            rel = cand["_relevance"]
            tags = [str(t) for t in (cand.get("tags") or []) if t]
            tags.extend(
                [
                    f"rel:{rel['composite_score']:.3f}",
                    f"ov:{rel['overlap']}",
                    f"ex:{rel['exact_boost']:.1f}",
                    f"rc:{rel['recency']:.2f}",
                    f"bw:{rel['backend_weight']:.2f}",
                    f"bs:{rel['base_score']:.2f}",
                ]
            )
            if user_only_render and transcript_like:
                # Epic 4: lean BEFORE the 800-char cut. Cut first, a long reply lost its
                # closing quote, the user-only regex no longer matched, and Orion's whole
                # reply rendered back into continuity (78 of 78 leaked pairs, 2026-12-01..07).
                lean = transcript_snippet_user_lean(snippet)
                if lean:
                    snippet = lean
            item = MemoryItemV1(
                id=str(cand.get("id") or cand["_relevance"]["key"]),
                source=source,
                source_ref=cand.get("source_ref"),
                uri=cand.get("uri"),
                score=max(0.0, min(1.0, composite_score)),
                ts=cand.get("ts"),
                title=cand.get("title"),
                snippet=str(snippet)[:800],
                tags=tags,
            )
            per_source[source] = per_source.get(source, 0) + 1
            selected_counts[source] = selected_counts.get(source, 0) + 1
            items.append(item)
            if transcript_like and transcript_norm:
                selected_transcripts.append(transcript_norm)
            if transcript_like and asst_norm:
                selected_orion_assistants.append(asst_norm)
        elif drop_reason:
            drop_counts[drop_reason] = drop_counts.get(drop_reason, 0) + 1

        if diagnostic:
            ranking_debug.append(
                {
                    "id": str(cand.get("id") or cand["_relevance"]["key"]),
                    "source": source,
                    "rank": idx,
                    "selected": selected,
                    "composite_score": cand["_relevance"]["composite_score"],
                    "backend_weight": cand["_relevance"]["backend_weight"],
                    "overlap": cand["_relevance"]["overlap"],
                    "exact_boost": cand["_relevance"]["exact_boost"],
                    "text_similarity": cand["_relevance"]["text_similarity"],
                    "recency": cand["_relevance"]["recency"],
                    "entity_relatedness_boost": cand["_relevance"].get("entity_relatedness_boost"),
                    "drop_reason": drop_reason or None,
                    "key_type": cand["_relevance"].get("key_type"),
                }
            )

    rendered, budget_dropped = render_items(items, render_budget, **_render_kwargs(profile, diagnostic=diagnostic))
    diag_payload: Dict[str, Any] | None = None
    if diagnostic:
        diag_payload = {
            "transcript_dedupe_collapsed": transcript_dedupe_count,
            "novelty_drop_count": novelty_drop_count,
            "duplicate_orion_reply_drop_count": duplicate_orion_reply_drop_count,
            "drop_counts": drop_counts,
            "source_candidate_counts": backend_counts,
            "source_selected_counts": selected_counts,
            "contaminated_recall_filtered_count": contaminated_recall_filtered_count,
            "contaminated_recall_sanitized_count": contaminated_recall_sanitized_count,
        }
        if budget_dropped:
            diag_payload["budget_dropped"] = budget_dropped
    stats = MemoryBundleStatsV1(
        backend_counts=backend_counts,
        latency_ms=latency_ms,
        profile=profile.get("profile"),
        diagnostic=diag_payload,
    )
    return MemoryBundleV1(rendered=rendered, items=items, stats=stats), ranking_debug


CONTINUITY_DEFAULT_MAX_ORION_SHARE = 0.25
CONTINUITY_DEFAULT_ORION_FLOOR_CHARS = 280


def _bound_continuity_self_echo(bundle: MemoryBundleV1, profile: Dict[str, Any]) -> Dict[str, Any] | None:
    """Epic 4 self-echo bound (continuity_authorship.py). Puts the thread in time order, caps
    Orion's share, re-renders, and stamps who wrote the lines that actually rendered on
    bundle.stats.diagnostic. Returns the stamp, or None when fusion selected nothing. Lines
    with no author tag are never capped; they are counted as `unknown_chars` / `unknown_lines`
    so a source that bypasses the rule shows up in the stamp instead of hiding (Orion r1 q4).
    With the bound off, or with no tagged line at all, the thread re-renders exactly as fusion
    rendered it and only the stamp is added."""
    selected = list(bundle.items)
    if not selected:
        return None
    any_tagged = any(continuity_authorship.item_author(it)[0] != continuity_authorship.UNKNOWN for it in selected)
    max_share = continuity_authorship.clamp_share(
        profile.get("continuity_max_orion_share", CONTINUITY_DEFAULT_MAX_ORION_SHARE)
    )
    floor_chars = max(0, int(profile.get("continuity_orion_floor_chars", CONTINUITY_DEFAULT_ORION_FLOOR_CHARS)))
    latest_user = continuity_authorship.latest_user_item_id(selected)
    if any_tagged and bool(profile.get("continuity_self_echo_bound_enabled", True)):
        # Oldest first, so the thread reads in the order it happened; lines without a time
        # keep fusion's order ahead of the timed ones (stable sort).
        ordered = sorted(selected, key=lambda it: (it.ts is not None, it.ts or 0.0))
        items, stamp = continuity_authorship.apply_self_echo_bound(
            ordered, max_share=max_share, floor_chars=floor_chars
        )
    else:
        items = selected
        stamp = continuity_authorship.measure_only(selected, max_share=max_share, floor_chars=floor_chars)
    emitted: set[str] = set()
    rendered, _ = render_items(
        items,
        int(profile.get("render_budget_tokens", 256)),
        **_render_kwargs(profile),
        emitted_out=emitted,
    )
    rendered_items = [it for it in items if it.id in emitted]
    # The stamp describes what the motor sees: re-measure on the lines that rendered.
    stamp.update(continuity_authorship.measure(rendered_items))
    stamp["rendered_lines"] = len(rendered_items)
    stamp["unknown_lines"] = sum(
        1 for it in rendered_items if continuity_authorship.item_author(it)[0] == continuity_authorship.UNKNOWN
    )
    # selected_ids keeps its meaning (fusion's picks; the #3533 read log and the scoreboard read
    # it as a series), so the worker reads fusion_selected_ids for it (Orion r2 q4). What reached
    # the prompt is rendered_ids; not_rendered_ids is the difference (empty or past the budget).
    stamp["fusion_selected_ids"] = [it.id for it in selected]
    # Same turn id selected more than once (fusion dedupes chat backends by turn id, so any
    # value above 0 means a path that bypasses that key). Acceptance fails on it (r3 q1).
    chat_ids = [it.id for it in selected if str(it.source or "").strip().lower() in CHAT_TURN_ID_SOURCES]
    stamp["duplicate_turn_ids"] = len(chat_ids) - len(set(chat_ids))
    stamp["rendered_ids"] = [it.id for it in rendered_items]
    stamp["not_rendered_ids"] = [it.id for it in selected if it.id not in emitted][:12]
    stamp["latest_user_line_kept"] = latest_user is None or latest_user in emitted
    bundle.items = rendered_items
    bundle.rendered = rendered
    diag = dict(bundle.stats.diagnostic or {}) if bundle.stats else {}
    diag["continuity_authorship"] = stamp
    if bundle.stats is not None:
        bundle.stats.diagnostic = diag
    return stamp


def render_continuity_bundle(
    *,
    candidates: Iterable[Dict[str, Any]],
    profile: Dict[str, Any],
    query_text: str | None = None,
    latency_ms: int = 0,
    session_id: str | None = None,
) -> Tuple[MemoryBundleV1, List[Dict[str, Any]]]:
    """PCR Phase 1: sql_chat-only transcript-shaped render."""
    narrowed = dict(profile)
    narrowed.setdefault("max_total_items", 6)
    narrowed.setdefault("render_budget_tokens", 96)
    narrowed["render_lane"] = "continuity"
    bundle, ranking = fuse_candidates(
        candidates=candidates,
        profile=narrowed,
        latency_ms=latency_ms,
        query_text=query_text or "",
        session_id=session_id,
        substantive_query=False,
        diagnostic=False,
    )
    header = "[Recent thread — continuity only]\n"
    _bound_continuity_self_echo(bundle, narrowed)
    # No turns: no header (an empty shell in the chat prompt, #3461).
    body = (bundle.rendered or "").strip()
    rendered = header + body if bundle.items and body else ""
    if bundle.stats:
        bundle.stats.profile = str(profile.get("profile") or "chat.continuity.v1")
    bundle.rendered = rendered.strip()
    return bundle, ranking


# active_packet (rank 0) retired from chat recall, issue #3461.
_BELIEF_SOURCE_ORDER = {
    "concept_region": 1,
    "cards": 2,
    "rdf": 3,
    "rdf_chat": 4,
    # falkor_chat: same rank rdf_chat would occupy if "rdf".startswith
    # didn't shadow it below -- see that comment. Since "falkor_chat" does
    # NOT start with "rdf", this entry is actually reachable (unlike
    # rdf_chat's, which is pre-existing dead code below, not introduced
    # here).
    "falkor_chat": 4,
    # falkor_neighborhood is "rdf"'s (rank 3) direct swap-target, not
    # rdf_chat's -- same rank as "rdf", not "falkor_chat"'s 4. Needs its own
    # entry for the same reason falkor_chat does: "falkor_neighborhood" does
    # not start with "rdf", so without this it would fall through to the
    # dict's own 99 default instead of inheriting rdf's rank (live-caught in
    # review: confirmed _belief_source_rank('falkor_neighborhood') returned
    # 99, sorting dead last in PCR belief digests once flipped on).
    "falkor_neighborhood": 3,
    "graphiti": 6,
}


def _belief_source_rank(source: str) -> int:
    src = str(source or "unknown")
    # Pre-existing quirk, not introduced here: this catches "rdf_chat" too
    # (it starts with "rdf"), so _BELIEF_SOURCE_ORDER["rdf_chat"]'s own
    # entry is actually unreachable -- rdf_chat gets rdf's rank (3), not 4.
    # "falkor_chat" does NOT start with "rdf", so it correctly falls through
    # to its own dict entry above instead of inheriting this shadow.
    if src.startswith("rdf"):
        return _BELIEF_SOURCE_ORDER.get("rdf", 99)
    return _BELIEF_SOURCE_ORDER.get(src, 99)


# Tag worker._compute_entity_relatedness_boost_map stamps on every chat turn
# it injects because the turn mentions one of the query's own entities.
ENTITY_INJECTED_TAG = "entity_relatedness_injected"
# Belief-digest slots reserved for entity-injected turns. Without a reserve,
# top-ranked lines (then active_packet, weight 1.0 vs falkor_chat's 0.4) fill
# the small belief budget and the one turn that actually names who the user
# is talking about never renders (live: corr 21c8a610, 2026-10-14).
# 4, not 2: a person is usually mentioned in passing, and which of their turns
# says who they are cannot be known here. Live corr 21c8a610 found 4 turns
# naming the person; with 2 slots the one that says who they are was dropped.
_BELIEF_ENTITY_RESERVED_SLOTS = 4
_BELIEF_ENTITY_MIN_WORDS = 16


def _is_entity_injected(tags: Iterable[Any] | None) -> bool:
    return ENTITY_INJECTED_TAG in {str(t) for t in (tags or [])}


def _clamp_words(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " ..."


def _window_around_terms(text: str, terms: Iterable[str], max_words: int) -> str:
    """max_words of text centred on the first mention of any term (see _window_with_labels)."""
    return _window_with_labels(text, terms, max_words)[0]


def _window_with_labels(
    text: str, terms: Iterable[str], max_words: int, *, pair_user_chars: Optional[int] = None
) -> Tuple[str, int]:
    """(max_words of text centred on the first mention of any term, pair labels re-attached).

    An injected turn is in the digest BECAUSE it names someone in the query;
    clamping from its start (live corr 21c8a610) kept "Here are the photos of
    the sensor array..." and cut the mention it was injected for. The user's
    own words are searched first, then the whole turn. No term found: the
    opening, as before.

    `pair_user_chars`: length of the 'ExactUserText: "<prompt>"' part, when the fetch knows it.
    Then the prompt/reply boundary is exact even when the prompt or reply itself contains the
    word "OrionResponse:" (issue #4743 review). Without it, the boundary is the first
    "OrionResponse:" that follows a closing quote, as render_quoted_chat_text writes it.
    """
    words = (text or "").split()
    if len(words) <= max_words:
        return text, 0
    lowered = [w.lower() for w in words]
    wanted = [str(t).lower() for t in terms if str(t).strip()]
    user_end = _pair_user_end(text, words, pair_user_chars)
    hit = None
    for lo, hi in ((0, user_end), (0, len(words))):
        hit = next((i for i in range(lo, hi) if any(t in lowered[i] for t in wanted)), None)
        if hit is not None:
            break
    if hit is None:
        start = 0
    else:
        start = max(0, min(hit - max_words // 3, len(words) - max_words))
    if words[0] == "ExactUserText:":
        return _window_pair(words, user_end, start, max_words, hit)[:2]
    if hit is None:
        return _clamp_words(text, max_words), 0
    end = start + max_words
    return ("... " if start else "") + " ".join(words[start:end]) + (" ..." if end < len(words) else ""), 0


def _window_with_boundary(
    text: str, terms: Iterable[str], max_words: int, *, pair_user_chars: Optional[int] = None
) -> Tuple[str, int, Optional[int]]:
    """_window_with_labels plus the prompt/reply boundary in the returned text (chars of the
    'ExactUserText: "..."' part; 0 when only the reply half was kept; None when not a pair).
    The belief bound reads this boundary instead of searching for a label, so a prompt that
    quotes 'OrionResponse:' cannot move the split (Orion r1 q5 on PR #4786)."""
    words = (text or "").split()
    if not words or words[0] != "ExactUserText:":
        return (*_window_with_labels(text, terms, max_words, pair_user_chars=pair_user_chars), None)
    if len(words) <= max_words:
        return text, 0, pair_user_chars
    lowered = [w.lower() for w in words]
    wanted = [str(t).lower() for t in terms if str(t).strip()]
    user_end = _pair_user_end(text, words, pair_user_chars)
    hit = None
    for lo, hi in ((0, user_end), (0, len(words))):
        hit = next((i for i in range(lo, hi) if any(t in lowered[i] for t in wanted)), None)
        if hit is not None:
            break
    start = 0 if hit is None else max(0, min(hit - max_words // 3, len(words) - max_words))
    return _window_pair(words, user_end, start, max_words, hit)


def _pair_user_end(text: str, words: List[str], pair_user_chars: Optional[int]) -> int:
    """Word index of the reply label ("OrionResponse:") of a rendered pair, len(words) if none."""
    n = len(words)
    if pair_user_chars is not None and words and words[0] == "ExactUserText:":
        try:
            k = len(text[: max(0, int(pair_user_chars))].split())
        except (TypeError, ValueError):
            k = -1
        if 0 < k < n and words[k].startswith("OrionResponse:"):
            return k
        if k >= n:
            return n
    for i, w in enumerate(words):
        if w.startswith("OrionResponse:") and (i == 0 or words[i - 1].endswith('"')):
            return i
    return next((i for i, w in enumerate(words) if w.startswith("OrionResponse:")), n)


def _window_pair(
    words: List[str], user_end: int, start: int, max_words: int, hit: Optional[int] = None
) -> Tuple[str, int, int]:
    """A word window over an 'ExactUserText: "..." OrionResponse: "..."' row that keeps each half's
    label (issue #4743). The plain window dropped a label whenever the cut fell past it, so the
    belief digest showed Orion's old reply with no sign of who said it. Each kept half is
    re-labelled and re-quoted, with an ellipsis where it was cut; a re-attached label counts
    against max_words, so the window is never longer than before. The window shrinks from the
    end, or from the start when that would cut the matched word (`hit`). Returns (text, labels
    re-attached, chars of the user part in text)."""
    n = len(words)

    def halves(lo: int, hi: int) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (max(lo, 1), min(hi, user_end)), (max(lo, user_end + 1), min(hi, n))

    def extra_for(lo: int, hi: int) -> int:
        (us, ue), (rs, re_) = halves(lo, hi)
        return (1 if ue > us and lo > 0 else 0) + (1 if re_ > rs and not (lo <= user_end < hi) else 0)

    lo, hi = start, min(n, start + max_words)
    for _ in range(4):
        width = max(1, max_words - extra_for(lo, hi))
        new_lo, new_hi = lo, min(n, lo + width)
        if hit is not None and hit >= new_hi:
            new_hi = hit + 1
            new_lo = max(0, new_hi - width)
        if (new_lo, new_hi) == (lo, hi):
            break
        lo, hi = new_lo, new_hi
    (us, ue), (rs, re_) = halves(lo, hi)

    def part(label: str, a: int, b: int, first: int, last: int) -> str:
        text = " ".join(words[a:b])
        if a == first and text.startswith('"'):
            text = text[1:]
        if b == last and text.endswith('"'):
            text = text[:-1]
        head = "… " if a > first else ""
        tail = " …" if b < last else ""
        return f'{label} "{head}{text.strip()}{tail}"'

    out = []
    reattached = 0
    user_chars = 0
    if ue > us:
        out.append(part("ExactUserText:", us, ue, 1, user_end))
        reattached += 1 if lo > 0 else 0
        user_chars = len(out[0])
    if re_ > rs:
        out.append(part("OrionResponse:", rs, re_, user_end + 1, n))
        reattached += 0 if lo <= user_end < hi else 1
    return " ".join(out), reattached, user_chars


def _window_injected(cand: Dict[str, Any], word_cap: int) -> Dict[str, Any]:
    """An injected turn cut to its window. A cut that lost a pair label had it re-attached
    (_window_pair); the tag lets the belief stamp count those (issue #4743)."""
    raw = str(cand.get("text") or cand.get("snippet") or "")
    meta = cand.get("meta") or {}
    text, reattached, boundary = _window_with_boundary(
        raw, meta.get("entity_terms") or [], word_cap, pair_user_chars=meta.get("pair_user_chars")
    )
    if raw.startswith(SOMEONE_LABEL) and not text.startswith(SOMEONE_LABEL):
        text = f"{SOMEONE_LABEL} and Orion: {text}"
    tags = [t for t in (cand.get("tags") or []) if not str(t).startswith("belief_path:")]
    tags.append(belief_authorship.BELIEF_PATH_INJECTED_TAG)
    if reattached:
        tags.append(belief_authorship.LABEL_REATTACHED_TAG)
    return {**cand, "text": text, "meta": {**meta, "pair_user_chars": boundary}, "tags": tags}


def _tag_recency(cand: Dict[str, Any]) -> Dict[str, Any]:
    """A belief chat candidate that did not come by the entity injector came by recency (whole row).
    Never overwrites a path tag already set: an injected tag stays injected (Orion r1 q6 on PR #4810)."""
    if str(cand.get("source") or "") not in belief_authorship.CHAT_SOURCES:
        return cand
    tags = list(cand.get("tags") or [])
    if any(str(t).startswith("belief_path:") for t in tags):
        return cand
    return {**cand, "tags": [*tags, belief_authorship.BELIEF_PATH_RECENCY_TAG]}


def _tag_pair_boundary(cand: Dict[str, Any]) -> Dict[str, Any]:
    """Carry meta.pair_user_chars into a tag: fusion keeps tags on the item, not meta, and the
    belief bound needs the exact prompt/reply boundary of the item's text (Orion r1 q5)."""
    n = (cand.get("meta") or {}).get("pair_user_chars")
    if not isinstance(n, int) or str(cand.get("source") or "") not in belief_authorship.CHAT_SOURCES:
        return cand
    tags = [t for t in (cand.get("tags") or []) if not str(t).startswith(belief_authorship.PAIR_USER_CHARS_TAG)]
    return {**cand, "tags": [*tags, f"{belief_authorship.PAIR_USER_CHARS_TAG}{n}"]}


def _pcr_fuse_belief_with_entity_reserve(
    *,
    injected: List[Dict[str, Any]],
    rest: List[Dict[str, Any]],
    narrowed: Dict[str, Any],
    profile: Dict[str, Any],
    retrieval_intent: str,
    query_text: str,
    latency_ms: int,
    entity_boost_map: Optional[Dict[str, float]],
) -> Tuple[MemoryBundleV1, List[Dict[str, Any]]]:
    """Fuse entity-injected turns into reserved slots ahead of the normal
    belief order, clamp them to a share of the render budget, then fuse the
    rest into the remaining slots. Both passes go through fuse_candidates, so
    the same sanitize/low-info/dedupe rules apply to injected turns."""
    max_total = int(narrowed.get("max_total_items", 8))
    budget = int(narrowed.get("render_budget_tokens", 128))
    reserved = max(0, min(_BELIEF_ENTITY_RESERVED_SLOTS, max_total))
    # Half the belief budget goes to entity turns, split between them; the
    # default render estimator counts words. Each is cut to a window around
    # the name it was injected for, before fusion sees it.
    word_cap = max(_BELIEF_ENTITY_MIN_WORDS, budget // (2 * max(1, min(reserved, len(injected)))))
    injected = [_tag_pair_boundary(_window_injected(c, word_cap)) for c in injected]
    rest = [_tag_pair_boundary(_tag_recency(c)) for c in rest]
    inj_profile = dict(narrowed)
    inj_profile["max_total_items"] = reserved
    inj_profile["max_per_source"] = reserved
    inj_bundle, inj_ranking = fuse_candidates(
        candidates=injected,
        profile=inj_profile,
        latency_ms=latency_ms,
        query_text=query_text,
        substantive_query=True,
        diagnostic=False,
        entity_boost_map=entity_boost_map,
    )
    inj_items = list(inj_bundle.items)
    for item in inj_items:
        # Fusion may re-derive the snippet; keep it inside the cap.
        item.snippet = _clamp_words(str(item.snippet or ""), word_cap + 2)

    rest_profile = dict(narrowed)
    rest_profile["max_total_items"] = max(0, max_total - len(inj_items))
    rest_bundle, rest_ranking = fuse_candidates(
        candidates=rest,
        profile=rest_profile,
        latency_ms=latency_ms,
        query_text=query_text,
        substantive_query=True,
        diagnostic=False,
    )
    rest_items = sorted(
        rest_bundle.items,
        key=lambda item: (
            _belief_source_rank(str(item.source or "")),
            -float(item.score or 0.0),
            str(item.id or ""),
        ),
    )
    uncapped = inj_items + rest_items
    items, belief_stamp = _bound_belief_chat(uncapped, narrowed)

    header = f"[Durable beliefs — purposeful recall: {retrieval_intent}]\n"

    def _render(its: List[MemoryItemV1], emitted_out: set) -> str:
        body, _dropped = render_items(
            its,
            budget,
            profile_name=profile.get("profile"),
            diagnostic=False,
            budget_indicator=False,
            emitted_out=emitted_out,
        )
        return body

    emitted: set[str] = set()
    rendered_body = _render(items, emitted)
    _stamp_rendered(belief_stamp, items, emitted, uncapped=uncapped, render=_render)
    backend_counts: Dict[str, int] = dict(rest_bundle.stats.backend_counts if rest_bundle.stats else {})
    for src, n in ((inj_bundle.stats.backend_counts if inj_bundle.stats else {}) or {}).items():
        backend_counts[src] = backend_counts.get(src, 0) + n
    stats = MemoryBundleStatsV1(
        backend_counts=backend_counts,
        latency_ms=latency_ms,
        profile=str(profile.get("profile") or f"chat.belief.{retrieval_intent}.v1"),
        diagnostic={"belief_authorship": belief_stamp},
    )
    rendered_body = (rendered_body or "").strip()
    rendered = (header + rendered_body).strip() if rendered_body else ""
    bundle = MemoryBundleV1(rendered=rendered, items=items, stats=stats)
    return bundle, inj_ranking + rest_ranking


BELIEF_DEFAULT_MAX_ORION_SHARE = CONTINUITY_DEFAULT_MAX_ORION_SHARE
BELIEF_DEFAULT_ORION_FLOOR_CHARS = CONTINUITY_DEFAULT_ORION_FLOOR_CHARS


def _bound_belief_chat(
    items: List[MemoryItemV1], profile: Dict[str, Any]
) -> Tuple[List[MemoryItemV1], Dict[str, Any] | None]:
    """Issue #4743: label each belief chat line's reply as Orion's earlier words and cap Orion's
    share with the continuity allowance (belief_authorship.apply_belief_bound). The stamp is None
    when the digest has no chat line. Profile keys belief_max_orion_share,
    belief_orion_floor_chars and belief_self_echo_bound_enabled (default on) tune it."""
    if not any(str(it.source or "").strip().lower() in belief_authorship.CHAT_SOURCES for it in items):
        return items, None
    return belief_authorship.apply_belief_bound(
        items,
        max_share=profile.get("belief_max_orion_share", BELIEF_DEFAULT_MAX_ORION_SHARE),
        floor_chars=max(0, int(profile.get("belief_orion_floor_chars", BELIEF_DEFAULT_ORION_FLOOR_CHARS))),
        enabled=bool(profile.get("belief_self_echo_bound_enabled", True)),
    )


def _stamp_rendered(
    stamp: Dict[str, Any] | None,
    items: List[MemoryItemV1],
    emitted: set,
    *,
    uncapped: List[MemoryItemV1] | None = None,
    render: Any = None,
) -> None:
    """Re-measure the belief stamp on the lines that rendered: the stamp describes what the motor
    sees, after render's budget cut (same rule as the continuity stamp).

    With `uncapped` and `render`, it also renders the uncapped lines (labelled, cap off) once more
    at the same budget and stamps orion_chars_rendered_if_bound_off. A shorter Orion reply can let
    one more line fit the budget, so the cap could add Orion chars to the prompt instead of
    removing them; bound_added_orion_chars says when it did (Orion r2 on PR #4786)."""
    if stamp is None:
        return
    if uncapped is not None and render is not None:
        labelled_off, _ = belief_authorship.apply_belief_bound(
            list(uncapped), max_share=stamp["max_share"], floor_chars=stamp["floor_chars"], enabled=False
        )
        off_emitted: set[str] = set()
        render(labelled_off, off_emitted)
        off = belief_authorship.measure([it for it in labelled_off if it.id in off_emitted])
        stamp["orion_chars_rendered_if_bound_off"] = off["orion_reply_chars"] + off["orion_unprompted_chars"]
    rendered = [it for it in items if it.id in emitted]
    stamp.update(belief_authorship.measure(rendered))
    stamp["rendered_chat_lines"] = stamp.pop("chat_lines")
    # The cap fits Orion's room on every selected line, so over_allowance is 0 by construction.
    # Render's budget can then drop lines that were mostly Juniper's; re-check the allowance on
    # what rendered, so a digest left Orion-heavy by the budget cut shows up (issue #4743 review).
    room = belief_authorship.rendered_allowance(rendered, stamp["max_share"], stamp["floor_chars"])
    stamp["rendered_allowance_chars"] = room
    stamp["rendered_over_allowance"] = (
        bool(stamp.get("bound_enabled"))
        and stamp["orion_reply_chars"] + stamp["orion_unprompted_chars"] > room
    )
    stamp["chat_lines_selected"] = sum(
        1 for it in items if str(it.source or "").strip().lower() in belief_authorship.CHAT_SOURCES
    )
    # Selected chat lines that did not render: empty rows (empty_chat_lines) plus lines past the
    # render budget or dropped by render's duplicate-reply check (Orion r1 q6).
    stamp["chat_lines_not_rendered"] = stamp["chat_lines_selected"] - stamp["rendered_chat_lines"]
    if "orion_chars_rendered_if_bound_off" in stamp:
        stamp["bound_added_orion_chars"] = (
            stamp["orion_reply_chars"] + stamp["orion_unprompted_chars"] > stamp["orion_chars_rendered_if_bound_off"]
        )


def pcr_fuse_belief_candidates(
    *,
    candidates: Iterable[Dict[str, Any]],
    profile: Dict[str, Any],
    retrieval_intent: str,
    query_text: str = "",
    latency_ms: int = 0,
    entity_boost_map: Optional[Dict[str, float]] = None,
) -> Tuple[MemoryBundleV1, List[Dict[str, Any]]]:
    """PCR Phase 3: belief-lane fusion, ranked by _BELIEF_SOURCE_ORDER.

    Entity-injected chat turns (tagged ENTITY_INJECTED_TAG) get reserved
    slots ranked ahead of every other source; without any, behavior is
    unchanged. No items: empty string, never a bare header (#3461)."""
    filtered = [
        c
        for c in candidates
        if not _is_low_info_social_candidate(str(c.get("snippet") or c.get("text") or ""))
    ]
    injected = [c for c in filtered if _is_entity_injected(c.get("tags"))]
    if injected:
        narrowed = dict(profile)
        narrowed.setdefault("max_total_items", 8)
        narrowed["render_lane"] = "belief"
        return _pcr_fuse_belief_with_entity_reserve(
            injected=injected,
            rest=[c for c in filtered if not _is_entity_injected(c.get("tags"))],
            narrowed=narrowed,
            profile=profile,
            retrieval_intent=retrieval_intent,
            query_text=query_text,
            latency_ms=latency_ms,
            entity_boost_map=entity_boost_map,
        )
    filtered = [_tag_pair_boundary(_tag_recency(c)) for c in filtered]
    filtered.sort(
        key=lambda item: (
            _belief_source_rank(str(item.get("source") or "")),
            -float(item.get("score") or 0.0),
            str(item.get("id") or ""),
        )
    )

    narrowed = dict(profile)
    narrowed.setdefault("max_total_items", 8)
    narrowed["render_lane"] = "belief"
    bundle, ranking = fuse_candidates(
        candidates=filtered,
        profile=narrowed,
        latency_ms=latency_ms,
        query_text=query_text,
        substantive_query=True,
        diagnostic=False,
    )

    # Issue #4743: label and cap the chat lines, then re-render in fusion's order with fusion's
    # own render settings, so the digest reads as before apart from the chat lines.
    uncapped = list(bundle.items)
    bounded, belief_stamp = _bound_belief_chat(uncapped, narrowed)
    if bounded:

        def _render(its: List[MemoryItemV1], emitted_out: set) -> str:
            body, _dropped = render_items(
                its,
                int(narrowed.get("render_budget_tokens", 256)),
                **_render_kwargs(narrowed),
                emitted_out=emitted_out,
            )
            return body

        emitted: set[str] = set()
        bundle.rendered = _render(bounded, emitted)
        _stamp_rendered(belief_stamp, bounded, emitted, uncapped=uncapped, render=_render)
    reranked_items = sorted(
        bounded,
        key=lambda item: (
            _belief_source_rank(str(item.source or "")),
            -float(item.score or 0.0),
            str(item.id or ""),
        ),
    )
    bundle.items = reranked_items
    if bundle.stats is not None and belief_stamp is not None:
        bundle.stats.diagnostic = {**(bundle.stats.diagnostic or {}), "belief_authorship": belief_stamp}

    header = f"[Durable beliefs — purposeful recall: {retrieval_intent}]\n"
    rendered_body = bundle.rendered or ""
    if rendered_body and not rendered_body.startswith("["):
        bundle.rendered = header + rendered_body
    elif reranked_items:
        profile_name = profile.get("profile")
        rendered_body, _budget_dropped = render_items(
            reranked_items,
            int(narrowed.get("render_budget_tokens", 128)),
            profile_name=profile_name,
            diagnostic=False,
            budget_indicator=False,
        )
        bundle.rendered = header + rendered_body if (rendered_body or "").strip() else ""
    else:
        # No content: no header. A bare "[Durable beliefs ...]" line in the
        # chat prompt is an empty shell, not memory.
        bundle.rendered = ""

    if bundle.stats:
        bundle.stats.profile = str(profile.get("profile") or f"chat.belief.{retrieval_intent}.v1")
    bundle.rendered = bundle.rendered.strip()
    return bundle, ranking
