(() => {
  const sections = {
    snapshot: document.getElementById('causalGeometrySnapshot'),
    history: document.getElementById('causalGeometryHistory'),
    structure: document.getElementById('causalGeometryStructure'),
  };
  const proposalsContainer = document.getElementById('causalGeometryProposals');
  const sourceMeta = document.getElementById('causalGeometrySourceMeta');
  const actionError = document.getElementById('causalGeometryActionError');
  const refreshButton = document.getElementById('causalGeometryRefreshButton');

  async function fetchSection(path) {
    const res = await fetch(path, { headers: { 'Accept': 'application/json' } });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} for ${path}`);
    }
    return res.json();
  }

  function renderError(target, error) {
    if (!target) return;
    target.textContent = JSON.stringify({ degraded: true, error: String(error) }, null, 2);
  }

  function renderDegradedNotice(target, source, fallbackMessage) {
    if (!target) return;
    target.textContent = '';
    const message = document.createElement('div');
    message.className = 'text-xs text-gray-400';
    message.textContent = fallbackMessage;
    target.appendChild(message);

    const details = document.createElement('pre');
    details.className = 'text-[11px] text-gray-500 mt-2 whitespace-pre-wrap';
    details.textContent = JSON.stringify(source || {}, null, 2);
    target.appendChild(details);
  }

  function buildTable(headers) {
    const table = document.createElement('table');
    table.className = 'w-full text-left border-collapse';

    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    for (const header of headers) {
      const th = document.createElement('th');
      th.className = 'text-gray-400 border-b border-gray-700 py-1 pr-3 font-medium whitespace-nowrap';
      th.textContent = header;
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    table.appendChild(tbody);
    return { table, tbody };
  }

  function appendRow(tbody, values, rowClassName) {
    const row = document.createElement('tr');
    row.className = rowClassName;
    for (const value of values) {
      const td = document.createElement('td');
      td.className = 'py-1 pr-3 align-top';
      td.textContent = value === null || value === undefined || value === '' ? '—' : String(value);
      row.appendChild(td);
    }
    tbody.appendChild(row);
  }

  function snapshotIsV2(data) {
    const edges = Array.isArray(data?.edges) ? data.edges : [];
    if (edges.some((edge) => edge && edge.claim_kind)) return true;
    const notes = Array.isArray(data?.notes) ? data.notes : [];
    return notes.some((note) => typeof note === 'string' && note.includes('P(real)'));
  }

  // What message traffic says about a pair (issue #4869). Only the first two explain the number away.
  const PAIR_LINK_TEXT = {
    same_trail: 'same messages',
    same_publisher: 'same sender',
    sensor_service: 'sent by the sensor service',
    none: 'no traffic link found',
    unknown: 'not tested',
  };

  function linkedRowClass(row) {
    const explained = row?.link === 'same_trail' || row?.link === 'same_publisher';
    return `border-b border-gray-800 ${explained ? 'text-gray-500' : 'text-gray-300'}`;
  }

  function renderEdgesTable(container, edges, { isV2 } = { isV2: false }) {
    if (!container) return;
    container.textContent = '';
    if (!Array.isArray(edges) || edges.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-gray-400';
      empty.textContent = 'No edges in this snapshot.';
      container.appendChild(empty);
      return;
    }

    // V2 significance is P(real); leftover V1 rows store a p-value. Sort and label
    // accordingly so a p=0.001 V1 edge is not shown as 0.1% real under a P(real) header.
    const sorted = [...edges].sort((a, b) => {
      const aSig = Number(a?.significance) || 0;
      const bSig = Number(b?.significance) || 0;
      const pDelta = isV2 ? bSig - aSig : aSig - bSig;
      if (pDelta !== 0) return pDelta;
      return Math.abs(Number(b?.strength) || 0) - Math.abs(Number(a?.strength) || 0);
    });

    const scoreHeader = isV2 ? 'P(real)' : 'legacy p-value';
    const headers = isV2
      ? ['source_id', 'target_id', 'lag_sec', 'strength', scoreHeader, 'BH q', 'traffic link', 'pooled channel', 'claim_kind', 'n_samples']
      : ['source_id', 'target_id', 'lag_sec', 'strength', scoreHeader, 'claim_kind', 'n_samples'];
    const { table, tbody } = buildTable(headers);
    for (const edge of sorted) {
      const values = isV2
        ? [edge?.source_id, edge?.target_id, edge?.lag_sec, edge?.strength, edge?.significance, edge?.bh_q, PAIR_LINK_TEXT[edge?.link] ?? edge?.link, edge?.wildcard ? 'yes' : null, edge?.claim_kind, edge?.n_samples]
        : [edge?.source_id, edge?.target_id, edge?.lag_sec, edge?.strength, edge?.significance, edge?.claim_kind, edge?.n_samples];
      appendRow(tbody, values, linkedRowClass(edge));
    }
    container.appendChild(table);
  }

  function divergenceRowClassName(status, delta) {
    const absDelta = Math.abs(Number(delta) || 0);
    const base = 'border-b border-gray-800';
    if (status === 'both') {
      // A real observed-vs-designed edge with a meaningful drift is the thing an operator
      // should actually look at; keep small/no-delta "both" rows visually quiet.
      return absDelta > 0.05 ? `status-both ${base} text-amber-400` : `status-both ${base} text-gray-300`;
    }
    if (status === 'designed_only') {
      return `status-designed_only ${base} text-sky-400`;
    }
    if (status === 'observed_only') {
      return `status-observed_only ${base} text-purple-400`;
    }
    if (status === 'insufficient_data') {
      return `status-insufficient_data ${base} text-gray-500`;
    }
    return `${base} text-gray-300`;
  }

  function renderDivergenceTable(container, divergence) {
    if (!container) return;
    container.textContent = '';
    if (!Array.isArray(divergence) || divergence.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-gray-400';
      empty.textContent = 'No divergence entries in this snapshot.';
      container.appendChild(empty);
      return;
    }

    const { table, tbody } = buildTable(['source_id', 'target_id', 'status', 'observed', 'designed', 'delta']);
    for (const entry of divergence) {
      appendRow(
        tbody,
        [entry?.source_id, entry?.target_id, entry?.status, entry?.observed_strength, entry?.designed_weight, entry?.delta],
        divergenceRowClassName(entry?.status, entry?.delta),
      );
    }
    container.appendChild(table);
  }

  function renderSnapshot(target, payload) {
    if (!target) return;
    target.textContent = '';
    const source = payload?.source || {};
    const data = payload?.data;

    if (!data || source.degraded) {
      renderDegradedNotice(
        target,
        source,
        source.error ? `No snapshot available: ${source.error}` : 'No snapshot available.',
      );
      return;
    }

    const isV2 = snapshotIsV2(data);
    const summary = document.createElement('div');
    summary.className = 'text-[11px] text-gray-400 mb-2';
    summary.textContent =
      `snapshot_id=${data.snapshot_id ?? '—'} | generated_at=${data.generated_at ?? '—'} | ` +
      `window=${data.window_start ?? '—'}..${data.window_end ?? '—'} | ` +
      `designed_topology_version=${data.designed_topology_version ?? '—'} | ` +
      `score=${isV2 ? 'V2 P(real)' : 'legacy V1 p-value'}`;
    target.appendChild(summary);

    // insufficient_data means the measurement ran but found nothing significant --
    // a real, honest result, but one that must not read as "everything's fine and
    // quiet" the same way a genuinely healthy quiet snapshot would. Give it its own
    // visible banner instead of burying it in the dense summary line above.
    if (data.insufficient_data) {
      const banner = document.createElement('div');
      banner.className = 'text-xs text-amber-400 border border-amber-900/60 bg-amber-950/30 rounded px-2 py-1 mb-2';
      banner.textContent = 'insufficient_data: true — this cycle measured real data but no pair could be scored.';
      target.appendChild(banner);
    }

    if (!isV2) {
      const legacyBanner = document.createElement('div');
      legacyBanner.className = 'text-xs text-amber-400 border border-amber-900/60 bg-amber-950/30 rounded px-2 py-1 mb-2';
      legacyBanner.textContent = 'Pre-V2 / leftover snapshot: the score column is a p-value, not P(real). Smaller is stronger.';
      target.appendChild(legacyBanner);
    }

    // 24h producer interval plus slack. Stale generated_at is the alarm when a
    // measurement fails and publishes nothing (`causal_geometry_production_cycle_measurement_failed`).
    const generatedAtMs = Date.parse(data.generated_at || '');
    if (Number.isFinite(generatedAtMs) && (Date.now() - generatedAtMs) > 36 * 3600 * 1000) {
      const staleBanner = document.createElement('div');
      staleBanner.className = 'text-xs text-amber-400 border border-amber-900/60 bg-amber-950/30 rounded px-2 py-1 mb-2';
      staleBanner.textContent = 'Stale snapshot: generated_at is more than 36 hours old. The last measurement likely failed and Hub is showing an aged row.';
      target.appendChild(staleBanner);
    }

    const edgesHeading = document.createElement('div');
    edgesHeading.className = 'text-xs font-medium text-gray-300 mt-2 mb-1';
    edgesHeading.textContent = 'Edges (observed)';
    target.appendChild(edgesHeading);
    // Said from the snapshot's own note: a failed link read, or a snapshot from before the filter, removed nothing.
    const filtered = (data.notes || []).some((n) => String(n).startsWith('same-trail pairs'));
    const trailLine = document.createElement('div');
    trailLine.className = `text-[11px] mb-1 ${filtered ? 'text-gray-400' : 'text-amber-400'}`;
    trailLine.textContent = filtered
      ? 'Pairs that carry the same messages are left out of this table.'
      : 'Pairs that carry the same messages were NOT left out of this table.';
    target.appendChild(trailLine);
    const edgesContainer = document.createElement('div');
    edgesContainer.className = 'overflow-auto';
    target.appendChild(edgesContainer);
    renderEdgesTable(edgesContainer, data.edges, { isV2 });

    const divergenceHeading = document.createElement('div');
    divergenceHeading.className = 'text-xs font-medium text-gray-300 mt-3 mb-1';
    divergenceHeading.textContent = 'Divergence (observed vs. designed)';
    target.appendChild(divergenceHeading);
    const divergenceContainer = document.createElement('div');
    divergenceContainer.className = 'overflow-auto';
    target.appendChild(divergenceContainer);
    renderDivergenceTable(divergenceContainer, data.divergence);

    if (Array.isArray(data.notes) && data.notes.length > 0) {
      const notesHeading = document.createElement('div');
      notesHeading.className = 'text-xs font-medium text-gray-300 mt-3 mb-1';
      notesHeading.textContent = 'Notes';
      target.appendChild(notesHeading);
      const notesList = document.createElement('ul');
      notesList.className = 'list-disc list-inside text-[11px] text-gray-400';
      for (const note of data.notes) {
        const li = document.createElement('li');
        li.textContent = note;
        notesList.appendChild(li);
      }
      target.appendChild(notesList);
    }
  }

  function renderHistory(target, payload) {
    if (!target) return;
    target.textContent = '';
    const source = payload?.source || {};
    const data = payload?.data;

    if (!Array.isArray(data) || source.degraded) {
      renderDegradedNotice(
        target,
        source,
        source.error ? `No snapshot history available: ${source.error}` : 'No snapshot history available.',
      );
      return;
    }

    if (data.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-gray-400';
      empty.textContent = 'No snapshots in history yet.';
      target.appendChild(empty);
      return;
    }

    // Most recent first: a timeline reads top-to-bottom as "now back to earlier".
    const sorted = [...data].sort((a, b) => String(b?.generated_at ?? '').localeCompare(String(a?.generated_at ?? '')));

    const { table, tbody } = buildTable(['snapshot_id', 'generated_at', 'score_kind', 'insufficient_data', 'edge_count', 'divergence_count']);
    for (const snap of sorted) {
      const edgeCount = Array.isArray(snap?.edges) ? snap.edges.length : 0;
      const divergenceCount = Array.isArray(snap?.divergence) ? snap.divergence.length : 0;
      const scoreKind = snapshotIsV2(snap) ? 'V2 P(real)' : 'legacy p-value';
      appendRow(
        tbody,
        [snap?.snapshot_id, snap?.generated_at, scoreKind, Boolean(snap?.insufficient_data), edgeCount, divergenceCount],
        'border-b border-gray-800 text-gray-300',
      );
    }
    target.appendChild(table);
  }

  function fmtNum(value, digits) {
    return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : null;
  }

  // P(real) over 20 draws can only be 0.05..1.00, so show it as draws beaten ("17/20"), with the
  // minimum gap between the shifted copies it was scored against (Orion's review of PR #4846).
  function drawsBeaten(feature) {
    const n = feature.n_null;
    if (typeof feature.p_real !== 'number' || typeof n !== 'number') return null;
    const gap = typeof feature.null_min_gap_buckets === 'number' ? `, gap ${feature.null_min_gap_buckets}` : '';
    return `${Math.round(feature.p_real * n)}/${n}${gap}`;
  }

  // Rows come newest first, so data[i + 1] is the hour before. A changed channel set means the
  // two hours are different measurements; say so instead of letting the column read as a trend.
  function channelSetChanges(row, previous) {
    if (!previous) return [];
    const out = [];
    for (const [key, label] of [['body_coupling', 'body'], ['body_mind_coupling', 'body-mind']]) {
      const now = row?.[key]?.channel_set_hash;
      const before = previous?.[key]?.channel_set_hash;
      if (now && before && now !== before) out.push(`${label} channel set changed`);
    }
    return out;
  }

  function featureCells(feature) {
    if (!feature || typeof feature !== 'object') return [null, null, null, null];
    // z is judged against a few random draws, so show what was measured beside what chance gave (issue #5696).
    const parts = [feature.observed, feature.null_mean, feature.null_sd].map((v) => fmtNum(v, 2));
    const measured = parts.includes(null) ? null : `${parts[0]} vs ${parts[1]} ± ${parts[2]}`;
    return [measured, fmtNum(feature.z, 2), drawsBeaten(feature), feature.channels ?? null];
  }

  // The strongest body x mind pairs of the newest hour that names any.
  function renderTopPairs(target, rows) {
    const row = rows.find((r) => Array.isArray(r?.body_mind_coupling?.top_pairs));
    if (!row) return;
    const heading = document.createElement('div');
    heading.className = 'text-xs font-medium text-gray-300 mb-1';
    heading.textContent = `Strongest body-mind pairs, 24 h ending ${row.window_end ?? '—'}`;
    target.appendChild(heading);
    const { table, tbody } = buildTable(['body channel', 'mind channel', 'r', 'traffic link', 'pooled channel']);
    for (const pair of row.body_mind_coupling.top_pairs) {
      appendRow(
        tbody,
        [pair?.body, pair?.mind, fmtNum(pair?.r, 2), PAIR_LINK_TEXT[pair?.link] ?? pair?.link, pair?.wildcard ? 'yes' : null],
        linkedRowClass(pair),
      );
    }
    table.className += ' mb-3';
    target.appendChild(table);
  }

  // Layer 2 rows (Patch 4): one per hour, newest first. A missing feature shows as a dash, and
  // the row's notes say why (too little data, a group with no channels).
  function renderStructure(target, payload) {
    if (!target) return;
    target.textContent = '';
    const source = payload?.source || {};
    const data = payload?.data;
    if (!Array.isArray(data) || source.degraded) {
      renderDegradedNotice(
        target,
        source,
        source.error ? `No structure rows available: ${source.error}` : 'No structure rows available.',
      );
      return;
    }
    if (data.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-gray-400';
      empty.textContent = 'No hourly structure rows yet. The field digester writes one a few minutes after each hour.';
      target.appendChild(empty);
      return;
    }
    renderTopPairs(target, data);
    // The same note is on every new row, so it is shown once and the row keeps room for warnings.
    const isLeftOut = (note) => typeof note === 'string' && note.startsWith('body_mind_coupling leaves out');
    const leftOut = data.flatMap((r) => (Array.isArray(r?.notes) ? r.notes : [])).find(isLeftOut);
    // Rules are told apart by the channels a note names, not by its wording (Orion's review of PR #5690).
    const leftOutBy = (note) => ((note ?? '').match(/bus:[^\s,]+/g) ?? []).sort().join(', ');
    const lines = ['Measured vs chance: the hour\'s value, then the mean ± spread of its randomly shifted copies. The ± is the spread '
      + 'of chance, not the error of the measurement. With 20 copies, body-mind z moves by about 0.3 to 0.8 from the draws alone.'];
    if (leftOut) lines.push(`${leftOut}. Rows from before a change say what they left out then.`);
    for (const text of lines) {
      const line = document.createElement('div');
      line.className = 'text-[11px] text-gray-400 mb-2';
      line.textContent = text;
      target.appendChild(line);
    }
    const { table, tbody } = buildTable([
      'window_end', 'body measured vs chance', 'body z', 'body draws beaten', 'body ch',
      'body-mind measured vs chance', 'body-mind z (provisional)', 'body-mind draws beaten', 'whole-body ch', 'notes',
    ]);
    for (let i = 0; i < data.length; i += 1) {
      const row = data[i];
      const [bm, bz, bp, bch] = featureCells(row?.body_coupling);
      const [mm, mz, mp, mch] = featureCells(row?.body_mind_coupling);
      const changed = channelSetChanges(row, data[i + 1]);
      const rowNotes = Array.isArray(row?.notes) ? row.notes : [];
      const then = leftOutBy(rowNotes.find(isLeftOut));
      if (leftOut && row?.body_mind_coupling && then !== leftOutBy(leftOut)) {
        changed.push(`counts other channels (left out then: ${then || 'none'})`);
      }
      const notes = [...changed, ...rowNotes.filter((n) => !isLeftOut(n))].join('; ') || null;
      appendRow(
        tbody,
        [row?.window_end, bm, bz, bp, bch, mm, mz, mp, mch, notes],
        row?.insufficient_data ? 'border-b border-gray-800 text-gray-500' : 'border-b border-gray-800 text-gray-300',
      );
    }
    target.appendChild(table);
  }

  function setActionError(error) {
    if (!actionError) return;
    if (!error) {
      actionError.classList.add('hidden');
      actionError.textContent = '';
      return;
    }
    actionError.classList.remove('hidden');
    actionError.textContent = `Action failed: ${String(error)}`;
  }

  async function postAction(path, body = {}) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = payload?.detail ? JSON.stringify(payload.detail) : `HTTP ${res.status}`;
      throw new Error(`${path}: ${detail}`);
    }
    return payload;
  }

  function renderProposalCard(proposal) {
    const card = document.createElement('div');
    card.className = 'rounded border border-gray-700 bg-gray-900 p-3 space-y-1';

    const title = document.createElement('div');
    title.className = 'text-sm font-semibold text-gray-100';
    title.textContent = proposal.proposal_id || '(unknown proposal)';
    card.appendChild(title);

    const meta = document.createElement('div');
    meta.className = 'text-[11px] text-gray-400';
    meta.textContent = `${proposal.mutation_class || ''} | ${proposal.target_surface || ''} | ${proposal.subject_ref || ''} | risk=${proposal.risk_tier || ''}`;
    card.appendChild(meta);

    if (proposal.rationale) {
      const rationale = document.createElement('div');
      rationale.className = 'text-xs text-gray-300';
      rationale.textContent = proposal.rationale;
      card.appendChild(rationale);
    }

    // Surface the trial-runner's status (see orion/substrate/causal_geometry_producer.py --
    // every proposal gets a "trial_status:<status>" note appended before enqueueing). An
    // operator adopting a proposal should be able to tell at a glance whether real replay-
    // corpus evaluation backed it ("passed"/"failed") or none exists yet ("inconclusive") --
    // this must never be silently dropped between backend and UI.
    const notes = Array.isArray(proposal.notes) ? proposal.notes : [];
    const trialNote = notes.find((note) => typeof note === 'string' && note.startsWith('trial_status:'));
    if (trialNote) {
      const status = trialNote.slice('trial_status:'.length);
      const trial = document.createElement('div');
      const trialColor =
        status === 'passed' ? 'text-emerald-400' : status === 'failed' ? 'text-red-400' : 'text-amber-400';
      trial.className = `text-[11px] ${trialColor}`;
      trial.textContent =
        status === 'inconclusive'
          ? 'trial: inconclusive (no replay corpus registered for this mutation class yet)'
          : `trial: ${status}`;
      card.appendChild(trial);
    }

    const actions = document.createElement('div');
    actions.className = 'flex gap-2 pt-1';

    const adoptButton = document.createElement('button');
    adoptButton.type = 'button';
    adoptButton.textContent = 'Adopt';
    adoptButton.className = 'px-2 py-1 text-xs rounded border border-emerald-700 bg-emerald-900/40 hover:bg-emerald-800/60';
    adoptButton.addEventListener('click', async () => {
      const operatorId = window.prompt('Operator id for adoption:');
      if (!operatorId) return;
      setActionError(null);
      try {
        await postAction(`/api/causal-geometry/proposals/${encodeURIComponent(proposal.proposal_id)}/adopt`, {
          operator_id: operatorId,
          rationale: '',
        });
        await refresh();
      } catch (error) {
        setActionError(error);
      }
    });
    actions.appendChild(adoptButton);

    const rejectButton = document.createElement('button');
    rejectButton.type = 'button';
    rejectButton.textContent = 'Reject';
    rejectButton.className = 'px-2 py-1 text-xs rounded border border-red-700 bg-red-900/40 hover:bg-red-800/60';
    rejectButton.addEventListener('click', async () => {
      const operatorId = window.prompt('Operator id for rejection:');
      if (!operatorId) return;
      setActionError(null);
      try {
        await postAction(`/api/causal-geometry/proposals/${encodeURIComponent(proposal.proposal_id)}/reject`, {
          operator_id: operatorId,
          reason: '',
        });
        await refresh();
      } catch (error) {
        setActionError(error);
      }
    });
    actions.appendChild(rejectButton);

    card.appendChild(actions);
    return card;
  }

  function renderProposals(payload) {
    if (!proposalsContainer) return;
    proposalsContainer.textContent = '';
    const items = Array.isArray(payload?.data) ? payload.data : [];
    if (items.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-gray-400';
      empty.textContent = 'No pending proposals.';
      proposalsContainer.appendChild(empty);
      return;
    }
    for (const proposal of items) {
      proposalsContainer.appendChild(renderProposalCard(proposal));
    }
  }

  function renderProposalsError(error) {
    if (!proposalsContainer) return;
    proposalsContainer.textContent = JSON.stringify({ degraded: true, error: String(error) }, null, 2);
  }

  async function refresh() {
    const startedAt = new Date().toISOString();
    const endpoints = [
      ['snapshot', '/api/causal-geometry/snapshot'],
      ['history', '/api/causal-geometry/history?limit=20'],
      ['structure', '/api/causal-geometry/structure?limit=48'],
    ];

    const sectionRenderers = {
      snapshot: renderSnapshot,
      history: renderHistory,
      structure: renderStructure,
    };

    const meta = [];
    for (const [key, path] of endpoints) {
      try {
        const payload = await fetchSection(path);
        sectionRenderers[key](sections[key], payload);
        const src = payload?.source || {};
        meta.push({ section: key, kind: src.kind || 'unknown', degraded: Boolean(src.degraded), error: src.error || null });
      } catch (error) {
        renderError(sections[key], error);
        meta.push({ section: key, kind: 'fallback', degraded: true, error: String(error) });
      }
    }

    try {
      const payload = await fetchSection('/api/causal-geometry/proposals?limit=50');
      renderProposals(payload);
      const src = payload?.source || {};
      meta.push({ section: 'proposals', kind: src.kind || 'unknown', degraded: Boolean(src.degraded), error: src.error || null });
    } catch (error) {
      renderProposalsError(error);
      meta.push({ section: 'proposals', kind: 'fallback', degraded: true, error: String(error) });
    }

    if (sourceMeta) {
      sourceMeta.textContent = `last_refresh=${startedAt} | ${meta.map((m) => `${m.section}:${m.kind}${m.degraded ? ':degraded' : ''}`).join(' | ')}`;
    }
  }

  if (refreshButton) {
    refreshButton.addEventListener('click', () => {
      setActionError(null);
      void refresh();
    });
  }

  // Gentle polling: this is a nightly-cadence feature, not a live feed, so a slow interval
  // is enough to keep the tab reasonably fresh without hammering the endpoint. Pausing on
  // document hidden avoids polling background tabs; resuming does one immediate refresh so
  // the operator doesn't have to wait out a full interval after tabbing back in.
  const POLL_INTERVAL_MS = 45000;
  let pollTimer = null;

  function startPolling() {
    if (pollTimer) return;
    pollTimer = setInterval(() => {
      void refresh();
    }, POLL_INTERVAL_MS);
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      stopPolling();
    } else {
      startPolling();
      void refresh();
    }
  });

  void refresh();
  startPolling();
})();
