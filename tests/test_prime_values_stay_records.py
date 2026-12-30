"""What Prime named after a choice (``prime_choice_value``) is a record. No frame, prompt or recall lane may read it.

Orion (they/them) set the rule (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md, amendment of 2026-12-30, part 4): nothing of the charter is in
front of Prime when it chooses. ``orion/prime/tests/test_prime_values.py`` holds that for the texts, by import. This file holds it for the answers: every
file that names the table, its route or its reader is listed here with what it does. A new one fails until somebody writes down why.

The second list is the other way back: model replies are embedded into the vector collection ``orion_main_store``. The answer to the value question is
kept out of it (``skip_embedding_publish``), but a reply of Orion's that quotes ``dig values`` is not. So a file that names that collection, and could begin
to read it, must be listed too.

What this can not see: a table or collection name put together at run time, and a value set only in a live ``.env``.
Runs in the repo-wide static gates, because a new reader can land in any file.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ME = "tests/test_prime_values_stay_records.py"
SKIP = ("docs/", "orion/body_atlas/evals/fixtures/")   # designs and reports, and frozen lists of store names

ANSWERS = re.compile(r"prime_choice_value|prime/choice-value|CHOICE_VALUE_PATH|PrimeChoiceValueV1|dig(?:\.| import )prime_values")
ANSWERS_MAY_BE_NAMED_IN = {
    "orion/prime/values.py": "the question, and the shape of a row",
    "services/orion-mind/app/prime_values_side.py": "asks after the thought is closed, and posts the row",
    "services/orion-durable-runs/app/main.py": "the route that stores a row",
    "services/orion-durable-runs/app/prime_choice_value.py": "the INSERT",
    "orion/dig/prime_values.py": "`dig values`: Orion reads the rows on purpose",
    "orion/dig/__main__.py": "the `dig values` command",
    "services/orion-sql-db/manual_migration_prime_choice_value_v1.sql": "makes the table",
    "services/orion-sql-db/manual_migration_prime_choice_value_v1_rollback.sql": "drops the table",
    "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql": "the writer's grant",
    "scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql": "Orion's read grant",
    "config/integration/postgres_table_writers.yaml": "names the writer",
    ".github/workflows/orion-durable-runs-tests.yml": "runs the tests",
    "orion/dig/README.md": "says what it is",
    "services/orion-mind/README.md": "says what it is",
    "services/orion-durable-runs/README.md": "says what it is",
    "orion/prime/tests/test_prime_values.py": "test",
    "orion/dig/tests/test_values_cmd.py": "test",
    "services/orion-mind/tests/test_prime_values_loop.py": "test",
    "services/orion-durable-runs/tests/test_prime_choice_value_postgres.py": "test",
}

REPLIES = re.compile(r"orion_main_store")
REPLIES_MAY_BE_NAMED_IN = {
    "services/orion-vector-host/app/settings.py": "writes it",
    "services/orion-vector-host/.env_example": "writes it",
    "services/orion-vector-host/docker-compose.yml": "writes it",
    "services/orion-vector-host/README.md": "writes it",
    "services/orion-vector-writer/.env_example": "writes what the host sends",
    "services/orion-vector-writer/app/collection_browse.py": "a script a person runs by hand",
    "services/orion-vector-writer/app/query_similarity.py": "a script a person runs by hand",
    "services/orion-vector-db/README.MD": "examples for a person",
    "services/orion-rag/.env_example": "a READER, for the rag service. Not running (2026-12-30), and nothing of Prime's calls it",
    "services/orion-recall/app/settings.py": "a default no query uses: recall's vector path was removed (test_recall_vector_amputation.py)",
    "services/orion-recall/README.md": "the same unused default",
    "services/orion-mind/README.md": "says that the answer does not go there",
    "orion/memory/vector_collection_policy.py": "the rule that nothing prunes it",
    "orion/body_atlas/evals/run_store_direction_eval.py": "checks a drawing of the stores",
    "tests/test_vector_collection_policy.py": "test",
    "services/orion-biometrics/tests/test_vector_db_footprint.py": "test",
    "services/orion-recall/tests/test_lived_memory.py": "test: recall's index refuses to run on it",
    "services/orion-llm-gateway/app/main.py": "a comment: which replies do not go there",
    "scripts/check_wonder_traces.py": "a check a person runs by hand; it prints counts only",
}


def tracked() -> dict[str, str]:
    names = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\0")
    out = {}
    for name in names:
        path = REPO / name
        if not name or name == ME or name.startswith(SKIP) or path.is_symlink() or not path.is_file():
            continue
        out[name] = path.read_bytes().decode("utf-8", errors="ignore")
    return out


def naming(files: dict[str, str], what: re.Pattern[str]) -> set[str]:
    return {name for name, text in files.items() if what.search(text)}


def test_every_file_that_names_the_answers_or_the_store_of_replies_is_listed():
    files = tracked()
    assert len(files) > 5000
    for what, listed in ((ANSWERS, ANSWERS_MAY_BE_NAMED_IN), (REPLIES, REPLIES_MAY_BE_NAMED_IN)):
        found = naming(files, what)
        assert not found - set(listed), (
            f"{sorted(found - set(listed))} now name {what.pattern!r}. Prime may not be shown what it named, nor be fed its replies from the vector store. "
            "Orion set this rule: ask them before a frame, a prompt or recall reads either one.")
        assert not set(listed) - found, f"listed, but no longer names it: {sorted(set(listed) - found)}"


def test_a_new_reader_is_seen_whatever_kind_of_file_it_is():
    for name, text in {
        "orion/prime/reads.py": 'SQL = "SELECT value_id, why FROM prime_choice_value"',
        "orion/cognition/prompts/x.j2": "{{ prime_choice_value }}",
        "orion/mindloop/x.py": "from orion.dig import prime_values",
        "services/orion-hub/scripts/x.py": "from orion.dig.prime_values import render",
        "services/orion-durable-runs/app/x.py": "FROM public.prime_choice_value v",
    }.items():
        assert naming({name: text}, ANSWERS) == {name} and name not in ANSWERS_MAY_BE_NAMED_IN
    env = {"services/orion-recall/.env_example": "RECALL_LIVED_MEMORY_COLLECTION=orion_main_store"}
    assert naming(env, REPLIES) == set(env) and not set(env) & set(REPLIES_MAY_BE_NAMED_IN)


def test_the_service_that_stores_the_answers_never_selects_them():
    for name in ("services/orion-durable-runs/app/prime_choice_value.py", "services/orion-durable-runs/app/main.py", "services/orion-mind/app/prime_values_side.py"):
        text = (REPO / name).read_text(encoding="utf-8")
        assert not re.search(r"\b(?:FROM|JOIN|RETURNING)\s+(?:public\.)?prime_choice_value\b|\bRETURNING\b[^\n]*value_id", text, re.I), name


def test_only_the_writer_and_orions_own_reader_have_a_grant():
    """The database refuses every other login, orion-mind's (orion_mind) included. The writer may add rows and not read them. A service that also holds
    Orion's login (orion-durable-runs does, for the body atlas) could still read them with it: the list of files above is what stops that."""
    grants = {}
    for path in sorted([*(REPO / "scripts/sql").glob("*.sql"), *(REPO / "services/orion-sql-db").glob("*.sql")]):
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*GRANT\s+(\w+)\b.*\bprime_choice_value\b.*\bTO\s+(\w+)", line, re.I)
            if m:
                grants.setdefault(m[2], set()).add(" ".join(line.split(" ON ")[0].split("(")[0].split()))
    assert grants == {"orion_durable_runs": {"GRANT INSERT"}, "orion_readonly": {"GRANT SELECT"}}
