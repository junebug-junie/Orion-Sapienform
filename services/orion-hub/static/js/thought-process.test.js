const test = require('node:test');
const assert = require('node:assert/strict');
const thoughtProcess = require('./thought-process.js');

test('selectThoughtProcess prefers reasoning_trace.content', () => {
  const out = thoughtProcess.selectThoughtProcess({
    reasoning_trace: { content: 'trace content', text: 'trace text' },
    reasoning_content: 'fallback',
  });
  assert.equal(out.text, 'trace content');
  assert.equal(out.source, 'reasoning_trace');
});

test('selectThoughtProcess falls back to reasoning_trace.text', () => {
  const out = thoughtProcess.selectThoughtProcess({
    reasoning_trace: { text: 'trace text only' },
    reasoning_content: 'fallback',
  });
  assert.equal(out.text, 'trace text only');
  assert.equal(out.source, 'reasoning_trace');
});

test('selectThoughtProcess uses reasoning_content when trace missing', () => {
  const out = thoughtProcess.selectThoughtProcess({
    reasoning_content: 'content path',
  });
  assert.equal(out.text, 'content path');
  assert.equal(out.source, 'reasoning_content');
});

test('selectThoughtProcess uses reasoning metacog trace', () => {
  const out = thoughtProcess.selectThoughtProcess({
    metacog_traces: [
      { trace_role: 'stance', content: 'not selected' },
      { trace_role: 'reasoning', content: 'metacog reasoning' },
    ],
  });
  assert.equal(out.text, 'metacog reasoning');
  assert.equal(out.source, 'metacog');
});

test('selectThoughtProcess uses provider raw reasoning_content', () => {
  const out = thoughtProcess.selectThoughtProcess({
    raw: {
      metadata: { reasoning_content: 'provider reasoning', model: 'm1', provider: 'p1' },
    },
  });
  assert.equal(out.text, 'provider reasoning');
  assert.equal(out.source, 'provider');
  assert.equal(out.metadata.model, 'm1');
  assert.equal(out.metadata.provider, 'p1');
});

test('selectThoughtProcess returns null text when absent', () => {
  const out = thoughtProcess.selectThoughtProcess({});
  assert.equal(out.text, null);
  assert.equal(out.source, null);
});

test('selectThoughtProcess ignores empty strings', () => {
  const out = thoughtProcess.selectThoughtProcess({
    reasoning_trace: { content: '   ' },
    reasoning_content: '',
    metacog_traces: [{ trace_role: 'reasoning', content: '  ' }],
  });
  assert.equal(out.text, null);
  assert.equal(out.source, null);
});

test('selectThoughtProcess supports older message shape', () => {
  const out = thoughtProcess.selectThoughtProcess({
    reasoningTrace: { content: 'legacy trace' },
    routing_debug: { mode: 'brain' },
  });
  assert.equal(out.text, 'legacy trace');
  assert.equal(out.source, 'reasoning_trace');
  assert.equal(out.metadata.mode, 'brain');
});

test('resolveCorrelationId prefers trace_linkage canonical id', () => {
  const corr = thoughtProcess.resolveCorrelationId({
    correlation_id: 'cortex-different',
    trace_linkage: {
      correlation_id: 'hub-corr-abc',
      root_correlation_id: 'hub-corr-abc',
      cortex_correlation_id: 'cortex-different',
    },
  });
  assert.equal(corr, 'hub-corr-abc');
});

test('resolveCorrelationId prefers root_correlation_id', () => {
  const corr = thoughtProcess.resolveCorrelationId({
    correlation_id: 'child-corr',
    root_correlation_id: 'root-corr',
  });
  assert.equal(corr, 'root-corr');
});

test('buildExecutionStepsPanel returns collapsible section', () => {
  const panel = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    apiBaseUrl: 'http://localhost:8080',
    trace: {
      verb: 'chat_general',
      steps: [{
        step_name: 'collect_metacog_context',
        order: 0,
        status: 'success',
        latency_ms: 10,
        services: ['MetacogContextService'],
      }],
      complete: true,
    },
  });
  assert.ok(panel.includes('Execution Steps'));
  assert.ok(panel.includes('collect_metacog_context'));
  assert.ok(panel.includes('correlation_id: corr-1'));
  assert.ok(!panel.includes('open-organ-signals'));
  assert.ok(!panel.includes('Open in Grafana'));
});

test('buildExecutionStepsPanel links Grafana only for an http url', () => {
  const url = 'http://100.92.216.81:3001/explore?orgId=1&left=abc';
  const panel = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    trace: { grafana_explore_trace_url: url, otel_trace_id: 'ab'.repeat(16), steps: [] },
  });
  assert.ok(panel.includes('No execution steps cached for this turn.'));
  assert.ok(panel.includes('Open in Grafana'));
  assert.ok(panel.includes('href="http://100.92.216.81:3001/explore?orgId=1&amp;left=abc"'));
  assert.ok(panel.includes('target="_blank"'));
  assert.ok(panel.includes('rel="noopener noreferrer"'));
  assert.ok(!panel.includes('open-organ-signals'));

  const blocked = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    trace: { grafana_explore_trace_url: 'javascript:alert(1)', steps: [] },
  });
  assert.ok(!blocked.includes('Open in Grafana'));
  assert.ok(!blocked.includes('javascript:'));
});

test('buildExecutionStepsPanel names a stored lookup instead of an empty turn', () => {
  const panel = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    trace: {
      grafana_explore_trace_url: 'http://100.92.216.81:3001/explore?orgId=1&left=abc',
      otel_trace_id: 'ab'.repeat(16),
      steps: [],
      from_stored_lookup: true,
    },
  });
  assert.ok(panel.includes('Execution steps are gone from Hub'));
  assert.ok(!panel.includes('No execution steps cached for this turn.'));
  assert.ok(panel.includes('Open in Grafana'));
});

test('fetchCognitionTrace reports a failed stored lookup by its detail', async () => {
  const original = global.fetch;
  global.fetch = async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: 'cognition_trace_otel_lookup_failed' }),
  });
  try {
    const result = await thoughtProcess.fetchCognitionTrace('http://localhost:8080', 'corr-1');
    assert.equal(result.error, 'cognition_trace_otel_lookup_failed');
  } finally {
    global.fetch = original;
  }
});

test('buildExecutionStepsPanel prints a real trace id and skips zeros', () => {
  const tid = 'ab'.repeat(16);
  const panel = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    trace: { otel_trace_id: tid.toUpperCase(), steps: [] },
  });
  assert.ok(panel.includes(`otel_trace_id: ${tid}`));
  assert.ok(!panel.includes('Open in Grafana'));

  const zeros = thoughtProcess.buildExecutionStepsPanel({
    correlationId: 'corr-1',
    trace: { otel_trace_id: '0'.repeat(32), steps: [] },
  });
  assert.ok(!zeros.includes('otel_trace_id:'));
});

test('normalizeOutboundPayload preserves orion unified turn mode', () => {
  const lane = globalThis.OrionHubGroundedSmallLane;
  assert.ok(lane && typeof lane.normalizeOutboundPayload === 'function');
  if (typeof document !== 'undefined' && document.body) {
    document.body.dataset.orionChatLane = 'grounded_small';
  }
  const payload = { text_input: 'hello', mode: 'orion', verbs: [] };
  lane.normalizeOutboundPayload(payload);
  assert.equal(payload.mode, 'orion');
});
