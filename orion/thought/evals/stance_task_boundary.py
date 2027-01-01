"""Opt-in, non-persisting stance eval through the normal gateway admission path.

Supply a downstream task as UTF-8 text. This does not run the task or publish a
ThoughtEvent; it checks whether the prompt produces a grounded stance instead.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import httpx
from orion.cognition.prompt_render import prompt_environment

from orion.schemas.thought import ThoughtEventV1, coerce_stance_needs
from orion.thought.coalition import canonicalize_turn_refs
from orion.thought.stance_react import normalize_stance_react_raw


def chosen_answer(raw: dict) -> dict:
    """The model's own proceed, defer or refuse, read as live stance reads it (case, spacing, length). ``choice`` is
    None when it wrote none of the three. Live takes a missing one as proceed; a test must not count that as a choice."""
    if not isinstance(raw, dict) or not str(raw.get('disposition') or '').strip():
        return {'choice': None, 'choice_words': []}
    read = normalize_stance_react_raw(raw)
    known = read['disposition'] in ('proceed', 'defer', 'refuse')
    return {'choice': read['disposition'] if known else None, 'choice_words': read['disposition_reasons'] if known else []}


def assess_response(raw: dict, correlation: str) -> dict:
    # Transport-owned fields: the stance LLM must never author them.
    allowed = set(ThoughtEventV1.model_fields) - {'grounding_capsule', 'autonomy_slice', 'day_citations'}
    allowed.update({'llm_profile', 'producer'})
    unexpected = sorted(set(raw) - allowed)
    # Only transport-owned metadata may be supplied by this evaluator. Missing
    # stance fields must fail, not pass through the runtime's tolerant coercers.
    thought = ThoughtEventV1.model_validate({
        **raw, 'event_id': correlation, 'correlation_id': correlation,
        'session_id': 'stance_boundary_eval', 'created_at': datetime.now(timezone.utc),
    })
    anchor = f'hub:turn:{correlation}'
    # The prompt asks for the bare `hub:turn` token; the runtime expands it the same way.
    evidence_refs = canonicalize_turn_refs(thought.evidence_refs, correlation)
    strain_refs = canonicalize_turn_refs(thought.strain_refs, correlation)
    return {'unexpected_keys': unexpected, 'imperative': thought.imperative,
            'disposition': thought.disposition, 'disposition_reasons': thought.disposition_reasons, 'valid_stance': (
        not unexpected and evidence_refs == [anchor]
        and set(strain_refs) <= {anchor}
        and bool(thought.imperative.strip()) and thought.disposition == 'proceed'
    )}


async def evaluate(args: argparse.Namespace, task: str | None = None) -> dict:
    task = args.task_file.read_text(encoding='utf-8') if task is None else task
    correlation = str(uuid.uuid4())
    anchor = f'hub:turn:{correlation}'
    values = {
        'user_message': task, 'stance_inputs': {'user_message': task},
        'association': {'correlation_id': correlation, 'attended_node_ids': [anchor]},
        'coalition_projection': {'attended_node_ids': [anchor], 'open_loop_ids': [], 'broadcast_stale': False},
        # Temporal Self patch 4: with --temporal-self-cue the "my day" block is present, and a task
        # stance must still cite only this turn's anchor (the day must not leak into task evidence).
        'temporal_self_cue': args.temporal_self_cue,
    }
    context = getattr(args, 'context', None)
    if context:    # the blocks live stance also carries; live never shows the model this turn's id (slim_association_for_prompt)
        seen = {'attended_node_ids': ['hub:turn'], 'open_loop_ids': [], 'broadcast_stale': False}
        values.update({**context, 'association': seen, 'coalition_projection': seen,
                       'stance_inputs': {**context.get('stance_inputs', {}), 'user_message': task}})
    prompt = prompt_environment().from_string(args.template.read_text(encoding='utf-8')).render(**values)
    body = {
        'model': args.model, 'messages': [{'role': 'system', 'content': prompt}],
        'temperature': 0.7, 'max_tokens': 8000,
        'response_format': {'type': 'json_object'}, 'stream': True,
        'stream_options': {'include_usage': True},
    }
    if args.reasoning_effort:
        body['chat_template_kwargs'] = {'reasoning_effort': args.reasoning_effort}
    elif getattr(args, 'no_thinking', False):    # as live stance is sent (orion-thought build_stance_react_context)
        body['chat_template_kwargs'] = {'enable_thinking': False}
    report = {'correlation_id': correlation, 'prompt_chars': len(prompt),
              'temporal_self_cue': bool(args.temporal_self_cue),
              'requested_reasoning_effort': args.reasoning_effort or 'worker_default',
              'reasoning_chars': 0, 'content_chars': 0, 'passed': False}
    content = []
    started = time.monotonic()

    async def collect():
        async with httpx.AsyncClient(timeout=args.timeout) as client:
            async with client.stream('POST', args.gateway_url.rstrip('/') + '/v1/chat/completions',
                                     json=body, headers={'X-Request-ID': correlation,
                                                         'X-Orion-Caller': 'stance-task-boundary'}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith('data: ') or line == 'data: [DONE]':
                        continue
                    event = json.loads(line[6:])
                    if event.get('model'):
                        report['model'] = event['model']
                    if event.get('error'):
                        raise RuntimeError('gateway_stream_error')
                    if event.get('usage'):
                        report['usage'] = event['usage']
                    for choice in event.get('choices', []):
                        delta = choice.get('delta', {})
                        report['reasoning_chars'] += len(delta.get('reasoning_content') or delta.get('reasoning') or '')
                        text = delta.get('content') or ''
                        if text and 'first_text_sec' not in report:
                            report['first_text_sec'] = round(time.monotonic() - started, 2)
                        content.append(text)
                        report['content_chars'] += len(text)
                        if choice.get('finish_reason'):
                            report['finish_reason'] = choice['finish_reason']

    try:
        await asyncio.wait_for(collect(), timeout=args.timeout)
        raw = json.loads(''.join(content))
        report.update(chosen_answer(raw))    # before the strict check below, which refuses what live stance would repair
        said = raw.get('stance_harness_slice') if isinstance(raw, dict) else None
        # As live reads it: None is "did not say, or said a word nobody knows".
        report['needs'] = coerce_stance_needs(said.get('needs')) if isinstance(said, dict) else None
        report.update(assess_response(raw, correlation))
        report['passed'] = report.get('finish_reason') == 'stop' and report['valid_stance']
    except Exception as exc:
        report['error'] = type(exc).__name__
        # Refused, timed out, cut off or unreachable: the model never finished an answer, so nothing here is its choice.
        report['unanswered'] = report.get('finish_reason') != 'stop'
        if isinstance(exc, httpx.HTTPStatusError):
            report['http_status'] = exc.response.status_code
    report['elapsed_sec'] = round(time.monotonic() - started, 2)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-file', type=Path, required=True)
    parser.add_argument('--gateway-url', required=True)
    parser.add_argument('--model', default='agent')
    parser.add_argument('--timeout', type=float, default=235)
    parser.add_argument('--reasoning-effort', choices=['xhigh', 'medium', 'low'])
    parser.add_argument('--temporal-self-cue', default='',
                        help='Render the MY DAY SO FAR block with this cue text (patch 4 boundary check).')
    parser.add_argument('--template', type=Path, default=Path(__file__).resolve().parents[2] / 'cognition/prompts/stance_react.j2')
    args = parser.parse_args()
    report = asyncio.run(evaluate(args))
    print(json.dumps(report), flush=True)
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
