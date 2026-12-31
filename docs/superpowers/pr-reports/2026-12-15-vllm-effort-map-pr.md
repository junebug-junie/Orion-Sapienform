# fix(llm-gateway): agent turns work on hecate again, with the thinking-effort map kept on the model

## Why this exists

Every Hub agent turn sent to hecate's deep thinker fails. Claude Code asks for thinking effort `high`. The Qwen3.8 model on hecate does not know that word, so the worker answers with an error (HTTP 400), and the turn retries until it dies.

## The broader arc

Hecate's deep reasoning lane (`docs/runbooks/hecate-deep-thinking.md`): a slow, long-context model that Orion and Juniper can hand hard work to. This makes that lane usable from a Hub agent turn.

## What came before

- PR #3358 added the deep reasoning lane on hecate and its context checks. This fixes a request shape those checks did not cover.
- PR #3361 made the faster DFlash2 setup the committed one. This leaves that setup alone.

## Related tickets

- The map in this change is still kept by hand. Having hecate's worker test its own model and report the levels it accepts is issue #5126, which stays open.

## What this changes

- A Hub agent turn on hecate has its `high` or `max` changed to `xhigh`, the word this model knows. Juniper chose `xhigh` over `medium`.
- The translation is written on the model's own entry in `config/llm_profiles.yaml`. A model that needs no translation gets exactly what the caller sent.
- If someone changes the model on hecate and forgets the translation, a test fails and says what to do.

## What this does not do

- It is not yet proven on the running system. The gateway has not been rebuilt, and no full agent turn has finished on hecate with this change.
- `xhigh` may think longer than `high` would have. The extra time and tokens are not measured.
- It does not translate `minimal` or `none`. This model has no honest match for them.
- The test notices a changed model path. It does not notice new weights under the same path, and it cannot tell whether a new map is right.

## Summary

- New `effort` field on LLM profiles: `checked_for` (the model the map was checked against) and `aliases` (caller's word to model's word).
- The gateway applies the map of the profile the GPU pool granted, for vLLM grants only, on both the HTTP and the bus path.
- All three vLLM profiles state the field. Only `deep.thinker.v1` has entries.
- The gateway logs an error at startup if it loaded no profiles, because then nothing is translated.
- Each rewrite logs one line: `vllm_effort_rewritten` with the correlation id, profile, field, word in and word out.
- The compose file now has a default path for the profile file.

## Outcome moved

Claude Code agent turns on `deep.thinker.v1` should stop returning 400. Evidence for the cause: turn `d6827fa7-48b3-41f6-beb6-f90f1b47a38e`, and gateway probes on 2026-12-15 (`high` 400, `max` 400, `xhigh` 200). hecate's own log printed `Unexpected reasoning effort high` at 06:23:35 and 06:24:12 UTC, the same seconds that turn's last two requests failed.

## Current architecture

The gateway forwarded a caller's effort word unchanged to whichever worker got the job. Nothing recorded which words a model accepts.

## Architecture touched

`orion-llm-gateway` and the shared `config/llm_profiles.yaml`. llama.cpp and Strata grants are not touched.

## Files changed

- `config/llm_profiles.yaml`: the `effort` field on the three vLLM profiles
- `services/orion-llm-gateway/app/profiles.py`: the field's model
- `services/orion-llm-gateway/app/vllm_effort.py`: looks up the granted profile and translates
- `services/orion-llm-gateway/app/passthrough_proxy.py`: HTTP path
- `services/orion-llm-gateway/app/main.py`: bus path
- `services/orion-llm-gateway/README.md`: how it works
- `services/orion-llm-gateway/tests/test_vllm_dispatch.py`, `tests/test_vllm_effort_profiles.py`: tests
- `services/orion-lane-door/tests/test_door.py`: unrelated fix. A test used fixed November dates that aged past the 30-day log cleanup, so CI failed on any branch that runs it

## Schema / bus / API changes

- Added: `effort` on LLM profiles (config only, no bus schema)
- Removed: none
- Renamed: none
- Behavior changed: effort words are rewritten on vLLM grants whose profile has a map
- Compatibility notes: the model hosts and the GPU pool ignore the new key

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
services/orion-llm-gateway/tests     728 passed
services/orion-vllm-host/tests       57 passed
services/orion-llamacpp-host/tests   270 passed (LLM_PROFILE_NAME set)
orion/gpu_pool/tests                 812 passed, 1 failed
  test_lease_graph.py::test_graph_survives_restart_via_checkpoint
  (NameError FeedbackConfigSchema; fails the same way on the main checkout)
scripts/check_gpu_pool_config.py     ok
scripts/check_fcc_context_parity.py  ok

Break-it checks:
  change deep.thinker.v1's model_id only -> the guard test fails
  turn off the bus-path translation      -> the bus test fails
  drop the correlation id on the HTTP path -> the HTTP log test fails
```

## Evals run

```text
None. The live check after deploy is one real Hub agent turn on hecate, recording time and tokens.
```

## Docker/build/smoke checks

```text
Not run. No dependency, port or compose change. The live path is UNVERIFIED until the gateway is rebuilt.
```

## Review findings fixed

- Finding: if the profile file is missing, translation silently stops.
  - Fix: an error in the log at startup.
  - Evidence: `test_missing_profiles_file_is_loud_at_startup`
- Finding: no test used the gateway's own loader with the shipped file.
  - Fix: one that does, with nothing faked.
  - Evidence: `test_shipped_file_translates_what_claude_code_sends`
- Finding: the docs claimed every other effort word returns 400, and that any model swap is caught.
  - Fix: both now say only what was checked.
  - Evidence: README and the profile comment

- Finding (Orion): nothing in the log shows that a rewrite happened, or which word was sent.
  - Fix: one log line per rewrite, on both paths.
  - Evidence: `test_each_rewrite_logs_the_word_in_and_the_word_out` and the HTTP and bus dispatch tests
- Finding (Orion): the compose file passes the profile path with no default.
  - Fix: it defaults to the path inside the image.
  - Evidence: `test_compose_defaults_the_profile_path`
- Finding (second review): no test checked the log line on the HTTP path, and two wordings claimed too much.
  - Fix: the HTTP test checks the line; README and docstring corrected.
  - Evidence: `test_deep_anthropic_sends_only_efforts_the_template_accepts`

## Restart required

After merge, from the clean primary `main` checkout, once Juniper says OK:

```bash
scripts/safe_docker_build.sh orion-llm-gateway up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the profile file is copied into the gateway image. If hecate's model changes before the gateway is rebuilt, the old map applies until then.
- Mitigation: rebuild the gateway with any model change. Issue #5126 removes the hand-kept map.
- Concern: hecate went offline about 07:00 UTC on 2026-12-15, so the live check needs it switched on.
- Issues opened: issue #5126, and issue #5130 (hecate's worker labels this error as a context-size error). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5127
