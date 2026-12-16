from __future__ import annotations

import json
import subprocess
from pathlib import Path

HUB_ROOT = Path(__file__).resolve().parents[1]
MIND_PROVENANCE_JS = HUB_ROOT / "static" / "js" / "mind_provenance.js"


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=HUB_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return json.loads(proc.stdout.strip())


def test_fail_open_fixture_normalizer() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.failOpen;
const prov = OrionMindProvenance.normalizeMindRunProvenance(run);
const rows = OrionMindProvenance.normalizeMindPhaseRows(run);
const callouts = OrionMindProvenance.normalizeMindDerailments(run);
const html = OrionMindProvenance.renderMindDerailmentCallouts(callouts);
console.log(JSON.stringify({{
  cognition_path: prov.cognition_path,
  llm_attempted: prov.llm_attempted,
  failed_phase: prov.failed_phase,
  semantic_status: rows.find(r => r.phase === 'semantic_synthesis')?.status,
  has_fallback_row: rows.some(r => r.phase === 'deterministic_fallback'),
  callout_count: callouts.length,
  has_off_rails: html.includes('Where it went off rails'),
}}));
"""
    )
    assert out["cognition_path"] == "llm_fail_open_to_deterministic"
    assert out["llm_attempted"] is True
    assert out["failed_phase"] == "semantic_synthesis"
    assert out["semantic_status"] == "failed"
    assert out["has_fallback_row"] is True
    assert out["callout_count"] >= 1
    assert out["has_off_rails"] is True


def test_orch_http_failed_fixture_normalizer() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.orchHttpFailed;
const prov = OrionMindProvenance.normalizeMindRunProvenance(run);
const rows = OrionMindProvenance.normalizeMindPhaseRows(run);
const callouts = OrionMindProvenance.normalizeMindDerailments(run);
const html = OrionMindProvenance.renderMindDerailmentCallouts(callouts);
console.log(JSON.stringify({{
  cognition_path: prov.cognition_path,
  orch_http_failed: prov.orch_http_failed,
  has_orch_row: rows.some(r => r.phase === 'orch_mind_http'),
  callout_id: callouts[0] && callouts[0].id,
  title: callouts[0] && callouts[0].title,
  has_off_rails: html.includes('Where it went off rails'),
}}));
"""
    )
    assert out["cognition_path"] == "orch_mind_http_failed"
    assert out["orch_http_failed"] is True
    assert out["has_orch_row"] is True
    assert out["callout_id"] == "orch_mind_http_failed"
    assert "Orch timed out" in (out["title"] or "")
    assert out["has_off_rails"] is True


def test_success_fixture_normalizer() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.success;
const prov = OrionMindProvenance.normalizeMindRunProvenance(run);
const rows = OrionMindProvenance.normalizeMindPhaseRows(run);
const callouts = OrionMindProvenance.normalizeMindDerailments(run);
const html = OrionMindProvenance.renderMindDerailmentCallouts(callouts);
console.log(JSON.stringify({{
  cognition_path: prov.cognition_path,
  authorized: prov.authorized_for_stance_use,
  error_callouts: callouts.filter(c => c.severity === 'error').length,
  semantic_ok: rows.find(r => r.phase === 'semantic_synthesis')?.status,
  appraisal_ok: rows.find(r => r.phase === 'active_frontier_judge')?.status,
  stance_ok: rows.find(r => r.phase === 'stance_handoff')?.status,
  no_derailment_card: html.includes('without derailment'),
}}));
"""
    )
    assert out["cognition_path"] == "llm_synthesis"
    assert out["authorized"] is True
    assert out["error_callouts"] == 0
    assert out["semantic_ok"] == "ok"
    assert out["appraisal_ok"] == "ok"
    assert out["stance_ok"] == "ok"
    assert out["no_derailment_card"] is True


def test_success_without_attempted_flag_infers_llm_synthesis() -> None:
    """Historical runs may omit mind.llm_synthesis_attempted on the success path."""
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = {{
  ok: true,
  result_jsonb: {{
    ok: true,
    mind_quality: "meaningful_synthesis",
    brief: {{
      mind_quality: "meaningful_synthesis",
      mind_authorized_for_stance_skip: true,
      machine_contract: {{
        "mind.llm_synthesis_enabled": true,
        "mind.quality": "meaningful_synthesis",
        "mind.authorized_for_stance_skip": true,
        "mind.authorized_for_stance_use": true,
        "mind.phase_telemetry": [
          {{ phase_name: "semantic_synthesis", route: "quick", ok: true, parse_ok: true, validation_ok: true, elapsed_ms: 1504 }},
          {{ phase_name: "active_frontier_judge", route: "metacog", ok: true, parse_ok: true, validation_ok: true, elapsed_ms: 3470 }},
          {{ phase_name: "stance_handoff", route: "chat", ok: true, parse_ok: true, validation_ok: true, elapsed_ms: 4282 }},
        ],
      }},
    }},
  }},
}};
const prov = OrionMindProvenance.normalizeMindRunProvenance(run);
console.log(JSON.stringify({{
  cognition_path: prov.cognition_path,
  llm_attempted: prov.llm_attempted,
  final_source: prov.final_source,
}}));
"""
    )
    assert out["cognition_path"] == "llm_synthesis"
    assert out["llm_attempted"] is True
    assert out["final_source"] == "mind_llm_handoff"


def test_success_fixture_renders_brief_item_cards() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.success;
const html = OrionMindProvenance.renderMindProvenanceSections(run);
console.log(JSON.stringify({{
  has_items_section: html.includes('Mind synthesis items'),
  has_semantic_card: html.includes('shared evening moment'),
  has_frontier_card: html.includes('relationship_opportunity'),
  has_provenance: html.includes('Cognition path'),
}}));
"""
    )
    assert out["has_items_section"] is True
    assert out["has_semantic_card"] is True
    assert out["has_frontier_card"] is True
    assert out["has_provenance"] is True


def test_shadow_fixture_renders_shadow_fields() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.shadowSynthesis;
const prov = OrionMindProvenance.normalizeMindRunProvenance(run);
const html = OrionMindProvenance.renderMindBriefItems(run);
console.log(JSON.stringify({{
  cognition_path: prov.cognition_path,
  has_shadow_card: html.includes('Shadow synthesis'),
  has_attention: html.includes('evening plans with Robin'),
  has_projection_refs: html.includes('projection:relationship:0'),
}}));
"""
    )
    assert out["cognition_path"] == "deterministic_shadow"
    assert out["has_shadow_card"] is True
    assert out["has_attention"] is True
    assert out["has_projection_refs"] is True


def test_fail_open_fixture_phase_rows_expose_semantic_filter_counts() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = {{
  result_jsonb: {{
    brief: {{
      machine_contract: {{
        "mind.llm_fail_open_to_deterministic": true,
        "mind.semantic_claim_count": 0,
        "mind.phase_telemetry": [{{
          phase_name: "semantic_synthesis",
          route: "quick",
          ok: true,
          parse_ok: true,
          validation_ok: false,
          status: "filtered",
          error: "semantic_synthesis_empty",
          raw_claim_count: 2,
          retained_claim_count: 0,
          filtered_claim_count: 2,
          filter_reasons_by_count: {{ unsupported_or_weak: 2 }},
          authorization_reason: "semantic_synthesis_empty",
        }}],
      }},
    }},
  }},
}};
const rows = OrionMindProvenance.normalizeMindPhaseRows(run);
const sem = rows.find(r => r.phase === 'semantic_synthesis');
console.log(JSON.stringify({{
  retained: sem && sem.retained_claim_count,
  raw: sem && sem.raw_claim_count,
  error_has_counts: sem && String(sem.error || '').includes('raw=2'),
}}));
"""
    )
    assert out["retained"] == 0
    assert out["raw"] == 2
    assert out["error_has_counts"] is True


def test_filtered_empty_semantic_only_warns_not_failed_callout() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = {{
  result_jsonb: {{
    diagnostics: ["claims_generated=1", "claims_filtered=1", "dominant_filter_reason=unsupported_or_weak"],
    brief: {{
      machine_contract: {{
        "mind.llm_fail_open_to_deterministic": true,
        "mind.llm_synthesis_failed_phase": "semantic_synthesis",
        "mind.llm_synthesis_error_code": "semantic_synthesis_empty",
        "mind.phase_telemetry": [{{
          phase_name: "semantic_synthesis",
          route: "quick",
          ok: true,
          parse_ok: true,
          validation_ok: false,
          status: "filtered",
          error: "semantic_synthesis_empty",
          raw_claim_count: 1,
          retained_claim_count: 0,
          filtered_claim_count: 1,
        }}],
      }},
    }},
  }},
}};
const callouts = OrionMindProvenance.normalizeMindDerailments(run);
console.log(JSON.stringify({{
  ids: callouts.map(c => c.id),
}}));
"""
    )
    assert "semantic_filtered" in out["ids"]
    assert "semantic_failed" not in out["ids"]


def test_fail_open_fixture_still_renders_provenance_sections() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = OrionMindProvenance.MIND_PROVENANCE_FIXTURES.failOpen;
const html = OrionMindProvenance.renderMindProvenanceSections(run);
console.log(JSON.stringify({{
  has_off_rails: html.includes('Where it went off rails'),
  has_phase_table: html.includes('Phase provenance'),
  has_fallback_row: html.includes('deterministic_fallback'),
  has_orch_http: html.includes('orch_mind_http'),
}}));
"""
    )
    assert out["has_off_rails"] is True
    assert out["has_phase_table"] is True
    assert out["has_fallback_row"] is True
    assert out["has_orch_http"] is False


def test_schema_invalid_semantic_is_a_failure_not_a_guardrail_filter() -> None:
    out = _run_node(
        f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8');
eval(src);
const run = {{
  result_jsonb: {{
    diagnostics: ["semantic_schema_invalid"],
    brief: {{
      machine_contract: {{
        "mind.llm_fail_open_to_deterministic": true,
        "mind.llm_synthesis_failed_phase": "semantic_synthesis",
        "mind.llm_synthesis_error_code": "semantic_schema_invalid",
        "mind.semantic_claim_count": 0,
        "mind.phase_telemetry": [{{
          phase_name: "semantic_synthesis",
          route: "quick",
          ok: false,
          parse_ok: true,
          validation_ok: false,
          status: "schema_invalid",
          error: "semantic_schema_invalid:claims_missing:root_keys=semantic_claims",
        }}],
      }},
    }},
  }},
}};
const callouts = OrionMindProvenance.normalizeMindDerailments(run);
console.log(JSON.stringify({{
  ids: callouts.map(c => c.id),
}}));
"""
    )
    assert "semantic_failed" in out["ids"]
    assert "semantic_filtered" not in out["ids"]


def _semantic_cards(status: str, raw: int | None, filtered: int | None, **telemetry: bool) -> dict:
    run = {
        "result_jsonb": {
            "brief": {
                "machine_contract": {
                    "mind.llm_synthesis_enabled": True,
                    "mind.llm_synthesis_attempted": True,
                    "mind.llm_fail_open_to_deterministic": True,
                    "mind.llm_synthesis_failed_phase": "semantic_synthesis",
                    "mind.llm_synthesis_error_code": "semantic_synthesis_empty",
                    "mind.semantic_claim_count": 0,
                    "mind.phase_telemetry": [
                        {
                            "phase_name": "semantic_synthesis",
                            "ok": True,
                            "parse_ok": True,
                            "validation_ok": False,
                            "status": status,
                            "error": "semantic_synthesis_empty",
                            "raw_claim_count": raw,
                            "retained_claim_count": 0,
                            "filtered_claim_count": filtered,
                            **telemetry,
                        }
                    ],
                }
            }
        }
    }
    return _run_node(
        f"""
const fs = require('fs');
eval(fs.readFileSync({json.dumps(str(MIND_PROVENANCE_JS))}, 'utf8'));
const cards = OrionMindProvenance.normalizeMindDerailments({json.dumps(run)});
console.log(JSON.stringify(Object.fromEntries(cards.map(c => [c.id, c.severity]))));
"""
    )


def test_a_reply_with_no_claims_is_not_blamed_on_the_guardrails() -> None:
    cards = _semantic_cards("filtered", raw=0, filtered=0, normalized_from_wrapped_root=False)
    assert cards["semantic_nothing_claimed"] == "info"
    assert "semantic_filtered" not in cards
    assert "llm_fail_open" not in cards  # an empty list is an answer, not a failure


def test_an_empty_row_from_the_old_reader_says_the_claims_may_be_lost() -> None:
    cards = _semantic_cards("filtered", raw=0, filtered=0)
    assert cards["semantic_claims_maybe_lost"] == "warning"
    assert "semantic_nothing_claimed" not in cards and "semantic_filtered" not in cards
    assert "llm_fail_open" in cards


def test_a_row_without_the_counts_keeps_the_guardrail_card() -> None:
    cards = _semantic_cards("filtered", raw=None, filtered=None)
    assert "semantic_filtered" in cards and "semantic_nothing_claimed" not in cards


def test_claims_the_guardrails_removed_still_show_the_guardrail_card() -> None:
    cards = _semantic_cards("filtered", raw=2, filtered=2)
    assert cards["semantic_filtered"] == "warning"
    assert "semantic_nothing_claimed" not in cards
