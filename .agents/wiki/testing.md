# Tests and evals

Every feature ships with tests and evals.

Every bug fix ships with a regression test that would have caught the bug.

Use two lanes.

### Gate tests

Gate tests are deterministic, local, fast, and non-flaky.

They should usually run in under two seconds for the touched seam.

Examples:

```bash
pytest services/<service_name>/tests -q
pytest services/<service_name>/tests/test_<thing>.py -q
python3 scripts/check_env_template_parity.py
```

### Periodic evals

Evals measure quality or behavior that pure unit tests do not cover.

Examples:

```bash
pytest services/<service_name>/evals -q
.venv/bin/python services/<service_name>/evals/run_<thing>_eval.py
```

If the repo has no eval harness for the touched service, add the smallest useful one or say in the PR report that the service lacks one.

Do not claim eval coverage if only tests ran.

## Local gates

There is no single `make agent-check` command. Run these, then read `.github/workflows/` for the rest. Take the list from CI, not from memory: `.github/workflows/orion-static-gates.yml` runs on every pull request, and the `check-*` targets in the `Makefile` run single gates.

```bash
git diff --check
python3 scripts/sync_local_env_from_example.py --check
python3 scripts/check_env_template_parity.py
pytest services/<service_name>/tests -q
pytest services/<service_name>/evals -q   # if it has evals
```

## Is the test real?

- **Break the code and watch the test fail.** Delete the line that carries your main claim. If nothing goes red, that claim is untested.
- **Check that the break happened.** A replacement that matched nothing, or a run that could not import, also reads as "no failures".
- **Test the whole life of a thing,** not only the sum in the middle. State set by hand can hide a loop that never sets it.
- **Work out the expected value by hand.** A fixture can make any answer look right.
- **Test the real file.** A made-up one can hide a check that does nothing on the real one.
- **Checking that SQL text contains a `WHERE` proves nothing** about which rows come back.

## Is the run real?

- Run pytest from the service folder with `PYTHONPATH=<worktree>`, in the same command as the `cd`. Otherwise it can import the main checkout.
- There is no bare `python` on the host. Use the primary checkout's `.venv/bin/python`.
- A fresh worktree has no `.env`, so some tests fail there for that reason only.
- A baseline expires when you rebase. Run it again.
- Do not compare against a tree that someone is still editing.
- A test writes to `tmp_path`, never into the checkout: a leftover file there can stop a whole deploy. In CI, `.github/actions/clean-checkout-check` fails the job. A new CI job that runs tests gets it from `setup-orion-python`.
- A test must never reach the live database. Clear `DATABASE_URL` as well as setting your own.
- In a service image with a mounted worktree, add `-e PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider` and `--user`. Otherwise root owns the leftovers.
