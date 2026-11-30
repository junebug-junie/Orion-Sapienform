## Summary

- The Qwen3.5-9B lanes (quick, metacog and their variants, operator_fast, operator_metacog) returned HTTP 500 on two request shapes: a lone system message, and two leading system messages.
- This ships a patched chat template, `config/chat_templates/qwen3.5-9b.jinja`, and points the live 9B profile at it.
- The patch is the model's own template plus two edits, the same two the Bonsai template got: drop the "No user query found" error, and merge leading system messages into one.
- Request shapes that already worked render byte-identical (checked by test).

## Outcome moved

Any caller can now send a system-only or two-system request to a 9B lane without a 500. Before, this bug was fixed caller by caller (#3299, #3313).

## Current architecture

`orion-llamacpp-host` on circe gpu3 (llamacpp-fast, :8013) ran the GGUF's embedded template. The profile had no `chat_template_file`. Bonsai already uses the `chat_template_file` override (`app/main.py:438`).

## Architecture touched

- `config/llm_profiles.yaml`: profile `qwen35-9b-udq5kxl-v100-32gb-circe-shared-32k` gains `chat_template_file`.
- No service code changed. The existing override path adds `--jinja --chat-template-file` and fails closed if the file or flag is missing.

## Files changed

- `config/chat_templates/qwen3.5-9b.jinja`: the shipped template (generated).
- `config/llm_profiles.yaml`: points the live 9B profile at it.
- `services/orion-llamacpp-host/tests/qwen35_9b_template_patch.py`: the exact edits; regenerates the shipped file.
- `services/orion-llamacpp-host/tests/fixtures/chat_templates/qwen3.5-9b-ud-q5_k_xl.embedded.jinja`: the live `/props` template from circe (b10398), 2026-11-30.
- `services/orion-llamacpp-host/tests/test_qwen35_9b_chat_template.py`: old template refuses the bad shapes; new one renders them; old-good shapes byte-identical; late system still refused.
- `services/orion-llamacpp-host/tests/test_qwen35_fast_profile.py`: launch command now carries `--chat-template-file`.
- `.github/workflows/orion-gpu-pool-tests.yml`: runs both 9B test files in CI.
- `services/orion-llamacpp-host/README.md`: notes the 9B override.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the 9B lanes accept system-only and multi-leading-system requests. A leading `developer` message is merged into the system block (it raised before). A late system or developer message still raises.
- Compatibility notes: all previously accepted shapes in the test matrix render byte-identical.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-llamacpp-host
LLM_PROFILE_NAME=ci python -m pytest tests/test_bonsai_chat_template.py tests/test_qwen35_9b_chat_template.py tests/test_qwen35_fast_profile.py -q
148 passed
python -m pytest tests -q --ignore=tests/test_worker_announce.py
239 passed; 1 failed + 12 errors in test_prism_seat.py, identical on main (local env, not this patch).
test_worker_announce.py fails to collect on main too (needs LLM_PROFILE_NAME; CI sets it).
```

## Evals run

```text
None. The jinja2 render tests are the gate. The real-engine render is the post-deploy smoke below.
```

## Docker/build/smoke checks

```text
Pre-merge on circe (live image orion-llamacpp-host:0.1.0, b10398, CPU-only scratch container, removed after):
- --help lists --chat-template-file and --jinja; launcher resolves /app/config/chat_templates/qwen3.5-9b.jinja for both 9B profiles.
- /apply-template render equals the Python render on 24/24 shapes.
- system-only and two-system /v1/chat/completions: 200, 200.
Live 500 reproduced before the patch (issue #4038 comment):
POST localhost:8210/v1/chat/completions {"model":"quick","messages":[{"role":"system","content":"Reply: ready"}]} -> 500
Post-deploy smoke: same request, plus a two-system request, must return 200. UNVERIFIED until deploy.
```

## Review findings fixed

- Finding: README and patch docstring said "every request the old template accepted" renders byte-identical; the test covers a matrix of 6 shapes.
  - Fix: reworded both to "each accepted shape in the test matrix".
  - Evidence: README.md, qwen35_9b_template_patch.py docstring.
- Finding (CI): test_qwen35_fast_profile.py failed in CI because an earlier test had already loaded settings with the image default config path (/app/config), so the template file did not resolve.
  - Fix: the test sets settings.llm_profiles_config_path directly.
  - Evidence: CI's exact test list, run locally with LLM_PROFILE_NAME=ci: 226 passed.
- No material correctness findings. Reviewer traced empty system, list content, image-in-system, tool-after-system, developer role, and no-user think placement.

## Restart required

```bash
# on circe, from the clean primary main checkout after merge (config is baked into the image):
scripts/safe_docker_build.sh orion-llamacpp-host -f services/orion-llamacpp-host/docker-compose.atlas-workers.yml up -d --build llamacpp-fast
```

## Risks / concerns

- Severity: low
- Concern: tests render with Python jinja2, not llama.cpp's template engine (b10398). Bonsai runs the same constructs live on b10750.
- Mitigation: fail-closed boot on a missing file or flag; post-deploy smoke above. If the server rejects the template, remove the one `chat_template_file` line and rebuild.
- Concern: the historical 4k profile is not patched. No compose file or env selects it.
- Issues opened: #4057 (verify-live: the post-deploy checks), #4058 (follow-up: boot-time check that the GGUF's own template still matches the fixture). Issues closed: none. Relates to #4038, #4044.

## Orion review (round 1) answered

- Real flag probe and launcher path check ran in the live image on circe. Real llama.cpp render matched Python on 24/24 shapes in a CPU-only scratch container. System-only and two-system completions returned 200.
- 4k profile now carries the template; test_template_and_gguf_move_together guards it.
- 30-day journal on llamacpp-fast: 8 template 500s, all from 2026-11-30 probes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4056

🤖 Generated with [Claude Code](https://claude.com/claude-code)
