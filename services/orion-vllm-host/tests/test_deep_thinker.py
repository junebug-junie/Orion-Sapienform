import copy
import json
import itertools
from pathlib import Path
import runpy

import pytest

from app import main
from app.deep_budget import budget_error
from app.settings import Settings

ROOT = Path(__file__).resolve().parents[3]
EVAL = runpy.run_path(str(ROOT / 'services/orion-vllm-host/evals/deep_context.py'))


def test_internal_reserve_does_not_change_comparison_questions():
    seed = EVAL['trial_seed']
    for output in (16384, 32768):
        for repeat in range(3):
            assert seed(20261114, 262144-output, repeat, output) == seed(20261114, 262136-output, repeat, output, 8)
            assert seed(20261114, 132000, repeat, output) == seed(20261114, 132000, repeat, output, 8)


def test_deep_thinker_ships_validated_dflash_draft(monkeypatch):
    import json
    import yaml
    lock = json.loads((ROOT / 'services/orion-vllm-host/scripts/deep-thinker.lock.json').read_text())
    profile = yaml.safe_load((ROOT / 'config/llm_profiles.yaml').read_text())['profiles']['deep.thinker.v1']
    spec = profile['vllm']['speculative_config']
    assert spec == {'method': 'dflash', 'model': '/models/' + lock['draft']['directory'],
                    'num_speculative_tokens': 7, 'draft_tensor_parallel_size': 2,
                    'attention_backend': 'FLASH_ATTN_V100', 'kv_cache_dtype': 'auto'}
    monkeypatch.setattr(main, 'settings', Settings(_env_file=None, VLLM_PROFILE_NAME='deep.thinker.v1',
                        LLM_PROFILES_CONFIG_PATH=ROOT / 'config/llm_profiles.yaml'))
    cmd, _ = main.build_vllm_command_and_env()
    assert json.loads(cmd[cmd.index('--speculative-config') + 1]) == spec


def test_launch_has_two_cards_full_context_and_one_sequence(monkeypatch):
    monkeypatch.setattr(main, 'settings', Settings(_env_file=None, VLLM_PROFILE_NAME='deep.thinker.v1',
                        LLM_PROFILES_CONFIG_PATH=ROOT / 'config/llm_profiles.yaml'))
    cmd, env = main.build_vllm_command_and_env()
    for flag, value in {'--tensor-parallel-size': '2', '--max-model-len': '262144',
                        '--max-num-seqs': '1', '--attention-backend': 'FLASH_ATTN_V100',
                        '--kv-cache-dtype': 'fp8_e4m3', '--dtype': 'half'}.items():
        assert cmd[cmd.index(flag) + 1] == value
    assert env['CUDA_VISIBLE_DEVICES'] == '0,1'
    assert '--enable-prefix-caching' in cmd and '--enable-chunked-prefill' in cmd
    assert json.loads(cmd[cmd.index('--override-generation-config') + 1]) == {'max_new_tokens': 32768}


def test_budget_never_silently_shrinks_prompt_or_reasoning_reserve():
    assert budget_error({'max_tokens': 32768}, 229376, 262144) is None
    assert budget_error({'max_tokens': 16384}, 245760, 262144) is None
    assert budget_error({'max_tokens': 256}, 245761, 262144)
    assert budget_error({'max_tokens': 32768}, 229377, 262144)
    assert budget_error({'truncate_prompt_tokens': 132000}, 132000, 262144)
    assert budget_error({}, 132000, 8192)
    for value in (True, 0, 32769, '32768', 1.5):
        assert budget_error({'max_tokens': value}, 8192, 262144)


def test_evaluation_requires_actual_tokens_correct_model_and_completed_reasoning():
    expected = {'early': 'a', 'middle': 'b', 'late': 'c', 'total': 37}
    good = {'model': 'deep.thinker.v1', 'content': json.dumps(expected), 'finish_reason': 'stop',
            'usage': {'prompt_tokens': 132000, 'completion_tokens': 24}}
    def check(result):
        return EVAL['judge'](result, expected=expected, model='deep.thinker.v1',
                             prompt_tokens=132000, output_budget=32768)
    assert not check(good)
    for key, value in [('model', 'other'), ('content', ''), ('finish_reason', 'length'),
                       ('usage', {'prompt_tokens': 131072, 'completion_tokens': 24}),
                       ('usage', None), ('content', '{"total":37}')]:
        bad = copy.deepcopy(good)
        bad[key] = value
        assert check(bad)


def test_two_card_candidate_preserves_circe_and_routes():
    from orion.gpu_pool.config import load_pool_config
    live = load_pool_config()
    cfg = runpy.run_path(str(ROOT / 'services/orion-vllm-host/scripts/stage_pool.py'))['candidate'](2)
    assert cfg.roles['agent-deep'].cards == ['hecate-gpu0', 'hecate-gpu1']
    assert cfg.classes == live.classes and cfg.routes == live.routes
    for role in live.roles:
        if role != 'agent-deep':
            assert cfg.roles[role] == live.roles[role]


def test_strata_candidate_changes_only_hecate_backend():
    stage = runpy.run_path(str(ROOT / 'services/orion-vllm-host/scripts/stage_pool.py'))['candidate']
    baseline, challenger = stage(2), stage(2, 'strata')
    assert challenger.roles['agent-deep'].backend == 'strata'
    challenger.roles['agent-deep'].backend = 'vllm'
    assert challenger == baseline
    lapilli = stage(2, 'lapilli')
    assert lapilli.roles['agent-deep'].backend == 'lapilli'
    lapilli.roles['agent-deep'].backend = 'vllm'
    assert lapilli == baseline
    for backend in ('strata', 'lapilli'):
        with pytest.raises(ValueError):
            stage(1, backend)
    private = stage(2, 'vllm', commissioning=True)
    assert private.roles['agent-deep'].owner == ['operator_agent_deep']
    private.roles['agent-deep'].owner = baseline.roles['agent-deep'].owner
    assert private == baseline


def test_commissioning_is_private_only_while_both_cards_are_unlent():
    """Lent cards let borrowers onto the untested engine, so the runbook un-lends them before a window."""
    from orion.gpu_pool.scheduler import schedule, RoleLive, CardLive
    from orion.gpu_pool.tests.test_scheduler import lease, T0, grants
    stage = runpy.run_path(str(ROOT / 'services/orion-vllm-host/scripts/stage_pool.py'))['candidate']
    cfg = stage(2, 'lapilli', commissioning=True)
    roles = {name: RoleLive(name, name == 'agent-deep', 1, 262144, False) for name in cfg.roles}
    for lent in (False, True):
        cards = {name: CardLive(name, lent=lent and name.startswith('hecate-')) for name in cfg.cards}
        for work_class in ('agent', 'agent-deep'):
            queued = lease(work_class, lease_id=work_class, priority='system', kind='hold')
            assert grants(schedule(cfg, roles, cards, [queued], T0)) == ({work_class: 'agent-deep'} if lent else {})
    runbook = (ROOT / 'docs/runbooks/hecate-deep-thinking.md').read_text()
    window = runbook.split('### Lapilli challenger')[1].split('### Strata evidence')[0]
    assert window.index('Un-lend both cards') < window.index('hecate-deep.sh stop\n')


def test_commissioning_keeps_unvalidated_worker_private_and_heat_gated():
    from orion.gpu_pool.scheduler import schedule, RoleLive, CardLive
    from orion.gpu_pool.tests.test_scheduler import lease, T0, grants
    stage = runpy.run_path(str(ROOT / 'services/orion-vllm-host/scripts/stage_pool.py'))['candidate']
    cfg = stage(2, 'vllm', commissioning=True)
    roles = {name: RoleLive(name, name == 'agent-deep', 1, 262144, False) for name in cfg.roles}
    cards = {name: CardLive(name) for name in cfg.cards}
    for work_class in ('agent-deep', 'agent', 'metacog', 'fast', 'operator', 'operator_agent_deep'):
        queued = lease(work_class, lease_id=work_class, priority='background', kind='hold')
        actual = grants(schedule(cfg, roles, cards, [queued], T0))
        assert actual == ({work_class: 'agent-deep'} if work_class == 'operator_agent_deep' else {})
    queued = lease('operator_agent_deep', lease_id='op', priority='background', kind='hold')
    assert grants(schedule(cfg, roles, cards, [queued], T0, shed={'background': 'cabinet_hot'})) == {}


def test_prompt_builder_hits_exact_tokens_and_changes_trial_prefix():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            ids = messages[0]["content"].split() + ["assistant", "thinking"]
            return ids if kwargs.get('return_dict') is False else {'input_ids': ids, 'attention_mask': [1] * len(ids)}
    a, expected = EVAL['build_messages'](Tokenizer(), 8192, 123)
    b, _ = EVAL['build_messages'](Tokenizer(), 8192, 124)
    assert len(Tokenizer().apply_chat_template(a, return_dict=False)) == 8192
    assert a != b
    assert all(expected[key] in a[0]['content'] for key in ('early', 'middle', 'late'))


def test_hard_context_gold_includes_reassignment_decoy_conversion_and_date_updates():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]['content'].split()
    messages, expected = EVAL['build_messages'](Tokenizer(), 8192, 123, 'hard')
    assert len(Tokenizer().apply_chat_template(messages)) == 8192
    # Reference case: 2799 lb * .4536 + 686 kg + (686-67) kg = 2574.6264 kg;
    # Monday moved 3+3 days is Sunday; the replacement has badge 8147, not 5016.
    assert expected == {'current_badge': 8147, 'other_badge': 3683, 'total_kg': 2575,
                        'review_day': 'Sunday', 'previous_keeper': 'Mirela Cask'}
    assert '2799 pounds' in messages[0]['content'] and 'badge 5016' in messages[0]['content']


def test_memory_estimate_rejects_unaccounted_kv_head_replication():
    module = runpy.run_path(str(ROOT / 'services/orion-vllm-host/scripts/deep_memory.py'))
    cfg = json.loads((ROOT / 'docs/bench/2026-11-14-hecate-deep/model-config.json').read_text())
    row = module['budget'](cfg, 20559281336, 262144)
    assert row['components_gib_total']['attention_kv'] == 8
    assert row['status'] == 'ESTIMATE'
    with pytest.raises(ValueError, match='replication'):
        module['budget'](cfg, 20559281336, 262144, tp=3)


def test_planning_gold_is_optimal_over_all_topological_orders():
    rows = [json.loads(line) for line in (ROOT / 'services/orion-vllm-host/evals/deep_tasks.jsonl').read_text().splitlines()]
    gold = next(row['expected'] for row in rows if row['id'] == 'bounded-plan')
    tasks = {'A': ('cpu', 3, ()), 'B': ('gpu', 8, ('A',)), 'C': ('cpu', 5, ('A',)),
             'D': ('gpu', 4, ('B', 'C')), 'E': ('cpu', 2, ('D',)), 'F': ('cpu', 7, ('B',))}
    scores = []
    for order in itertools.permutations(tasks):
        end, free = {}, {'cpu': 0, 'gpu': 0}
        for name in order:
            resource, duration, deps = tasks[name]
            if not all(d in end for d in deps):
                break
            end[name] = max(free[resource], max((end[d] for d in deps), default=0)) + duration
            free[resource] = end[name]
        else:
            scores.append((max(end.values()), end['E']))
    assert (gold['makespan'], gold['E_start'] + 2) == min(scores)
    assert gold == {'makespan': 20, 'B_start': 3, 'C_start': 3, 'D_start': 11, 'E_start': 18, 'F_start': 11}


def test_source_filler_keeps_exact_tokens_facts_and_question():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]['content'].split()

        def encode(self, text, add_special_tokens=False):
            return text.split()

        def decode(self, ids, skip_special_tokens=False):
            return ' '.join(i for i in ids if not (skip_special_tokens and i == '<|im_end|>'))

    source = 'def scheduler(config): return decisions <|im_end|>'
    cedar, expected = EVAL['build_messages'](Tokenizer(), 8192, 123, 'hard')
    sourced, same = EVAL['build_messages'](Tokenizer(), 8192, 123, 'hard', source)
    content = sourced[0]['content']
    assert len(Tokenizer().apply_chat_template(sourced)) == 8192
    assert same == expected
    assert 'scheduler(config):' in content and 'cedar' not in content
    assert '<|im_end|>' not in content
    assert cedar[0]['content'].split()[-20:] == content.split()[-20:]
