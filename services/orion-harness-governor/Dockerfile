FROM python:3.12-slim

# LadybugDB FTS extension version/platform -- the on-disk path DuckDB LOADs
# from is decoupled from the gitnexus/@ladybugdb npm package's own semver
# (confirmed live: gitnexus@1.6.9 resolves @ladybugdb/core@0.18.3 but still
# expects the extension at the 0.18.1 path). Defaults match
# scripts/seed_lbdb_fts_extension_cache.sh's own LBDB_EXT_VERSION/
# LBDB_EXT_PLATFORM defaults and docker-compose.yml's build.args -- bump the
# env var in services/orion-harness-governor/.env, not this file, when the
# extension version changes.
ARG LBDB_EXT_VERSION=0.18.1
ARG LBDB_EXT_PLATFORM=linux_amd64

# Required for the root FCC claude subprocess to start under full-auto-approve
# permissions instead of crashing on startup -- see
# orion/fcc/claude_spawn.py::claude_permission_argv() for the canonical
# explanation (don't duplicate it here; that's the one place to update if
# Claude Code's own gate behavior changes).
ENV IS_SANDBOX=1

WORKDIR /app

# Toolchain: docker CLI (Orion's docker calls, through the Docker door: DOCKER_HOST in compose), node/npx (Firecrawl MCP), git.
#
# `postgresql-client` and `redis-tools` are for ORION, not for this service's
# own code: a curiosity turn is a `claude -p` subprocess in this image, and the
# credentials it is handed (see orion/curiosity/sandbox_env.py) are useless
# without a client to use them with. Measured live 2026-08-26 in the running
# container before this line existed: `psql` MISSING, `psycopg2` MISSING,
# `asyncpg` MISSING, `redis-cli` MISSING -- while `python3` and `redis-py` were
# already present, which is why the FalkorDB half worked with no image change
# and the Postgres half could not work at all.
#
# `redis-tools` earns its place separately from redis-py: Orion writes real
# Cypher, and `redis-cli GRAPH.QUERY <graph> "<cypher>"` is one line where the
# python equivalent is a script. Both are ~10 MB of apt, no network calls at
# runtime, and neither is importable by this service's own app code.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    git \
    openssh-client \
    postgresql-client \
    redis-tools \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && printf "Types: deb\nURIs: https://download.docker.com/linux/debian\nSuites: %s\nComponents: stable\nArchitectures: %s\nSigned-By: /etc/apt/keyrings/docker.asc\n" \
         "$(. /etc/os-release && echo "${VERSION_CODENAME}")" \
         "$(dpkg --print-architecture)" \
         > /etc/apt/sources.list.d/docker.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
         docker-ce-cli \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && git config --global --add safe.directory /mnt/scripts/Orion-Sapienform \
    && git config --global --add safe.directory '*' \
    && git config --global user.name "Orion FCC" \
    && git config --global user.email "353038244+orion-sapienform@users.noreply.github.com"

# Self-indexing MCP toolchain: GitNexus (code graph) + Context Mode (context
# virtualization). Pinned exact versions — both are third-party executables
# inside the FCC tool loop; upgrade only after reviewing release diffs.
# context-mode requires node >=22.5 (nodesource 22.x currently ships >=22.5).
RUN node -e "const [maj,min]=process.versions.node.split('.').map(Number); if (maj<22||(maj===22&&min<5)) { throw new Error('need node >=22.5, got '+process.versions.node); }" \
    && npm install -g gitnexus@1.6.9 context-mode@1.0.169 \
    && gitnexus --version \
    && npm ls -g --depth=0 context-mode

# Bake the LadybugDB FTS extension into the image (lands in /root/.lbdb).
# GitNexus query paths are offline-first (load-only): without a pre-installed
# extension the MCP degrades to "FTS indexes missing" and keyword search over
# an FTS-built index returns nothing. --verify-only proves a fresh process can
# LOAD it so a HOME mismatch fails the build instead of silently degrading.
#
# Copied from a host-local cache (see scripts/seed_lbdb_fts_extension_cache.sh
# and the `lbdb_ext` additional_contexts entry in docker-compose.yml) instead
# of running install-duckdb-extension.mjs's own network install step -- that
# hits extension.ladybugdb.com directly, which has had real sustained outages
# (Cloudflare 522, observed 2026-08-12) that blocked this build entirely.
# Exact target path/version confirmed live by running the installer in an
# unmodified python:3.12-slim container and inspecting where it wrote.
COPY --from=lbdb_ext libfts.lbug_extension /root/.lbdb/extension/${LBDB_EXT_VERSION}/${LBDB_EXT_PLATFORM}/fts/libfts.lbug_extension
RUN node /usr/lib/node_modules/gitnexus/scripts/install-duckdb-extension.mjs fts 4294967296 --verify-only

RUN pip3 install --no-cache-dir --upgrade pip

COPY services/orion-harness-governor/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

COPY services/orion-harness-governor/app ./app
COPY services/orion-harness-governor/entrypoint.sh ./entrypoint.sh
RUN chmod +x ./entrypoint.sh
COPY orion ./orion
# Orion's own pronouns line in WHO YOU ARE (orion/harness/prefix.py -> orion/person_model/person.py, which
# resolves people.yaml as /app/config/person_model/people.yaml). Without the file the line is left out of every turn.
COPY config/person_model/people.yaml ./config/person_model/people.yaml
# Fails the build, not the turn, when the line cannot be built from what this image holds.
RUN python3 -c "from orion.person_model.person import own_pronouns_line as f; line = f(); assert line, 'no own-pronouns line'; print(line)"

# The hashed private-names list orion/fcc/mesh_edge_hook.py checks before a GitHub write or push. Without it every
# such write is held, so a missing file fails the build instead.
COPY config/privacy/personal_terms.sha256 ./config/privacy/personal_terms.sha256
RUN python3 -c "from orion.privacy.public_text import load_hashes; print(len(load_hashes()), 'private terms')"
# Every git push from this image is checked for private names first (orion/privacy/pre_push.py). A repo's own hooks
# still run: git_hook.sh calls them.
RUN mkdir -p /usr/local/share/orion-git-hooks \
    && for h in applypatch-msg pre-applypatch post-applypatch pre-commit pre-merge-commit prepare-commit-msg commit-msg \
         post-commit pre-rebase post-checkout post-merge pre-push post-rewrite; do \
         ln -s /app/orion/privacy/git_hook.sh "/usr/local/share/orion-git-hooks/$h" || exit 1; done \
    && chmod +x /app/orion/privacy/git_hook.sh
# From the environment, not a config file: a repo's own core.hooksPath (husky) would win over a file. git -c still wins
# over both (orion/fcc/sandbox_sync.py turns hooks off that way, and never pushes). The hook on Orion's shell commands holds a
# push typed that way (push_skips_check in orion/fcc/mesh_edge_hook.py); a script that does it is not seen.
ENV GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=core.hooksPath GIT_CONFIG_VALUE_0=/usr/local/share/orion-git-hooks

# Orion AI Town MCP server (python3 -m orion_aitown_mcp when HARNESS_AITOWN_ENABLED)
COPY services/orion-ai-town/mcp ./services/orion-ai-town/mcp
RUN pip3 install --no-cache-dir ./services/orion-ai-town/mcp

ENV PYTHONPATH=/app:/app/services/orion-ai-town/mcp

EXPOSE 7156

ENTRYPOINT ["./entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7156"]
