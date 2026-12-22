(function (global) {
  const _stepCounts = new Map();   // correlation id -> steps seen; the rows themselves live only in the panel
  // Correlation ids whose card was already pinned to a message; late steps must not resurrect an inline card.
  const _finalizedTraces = new Set();
  const LIVE_ANCHOR_ID = 'conversation';
  const PREVIEW_MAX = 240;
  const CONTEXT_PRESSURE_NUDGE = 'Context nearly full — answer from what you have; no more tools.';

  function resolveAnchor(doc) {
    const root = doc || (typeof document !== 'undefined' ? document : null);
    return root && root.getElementById ? root.getElementById(LIVE_ANCHOR_ID) : null;
  }

  function clip(text, maxLen) {
    const limit = Number.isFinite(maxLen) ? maxLen : PREVIEW_MAX;
    const value = String(text || '').replace(/\s+/g, ' ').trim();
    if (!value) return '';
    return value.length <= limit ? value : `${value.slice(0, limit - 1)}…`;
  }

  function basename(path) {
    const raw = String(path || '').trim();
    if (!raw) return '';
    const parts = raw.split(/[/\\]/);
    return parts[parts.length - 1] || raw;
  }

  function formatToolInput(name, input) {
    const tool = String(name || 'tool').trim() || 'tool';
    const args = input && typeof input === 'object' ? input : {};
    if (tool === 'Read' || tool === 'Write' || tool === 'Edit') {
      const path = args.file_path || args.path || args.notebook_path;
      return path ? `${tool} ${basename(path)}` : tool;
    }
    if (tool === 'Glob') {
      return args.pattern ? `Glob ${clip(args.pattern, 80)}` : 'Glob';
    }
    if (tool === 'Grep') {
      const bits = [];
      if (args.pattern) bits.push(`"${clip(args.pattern, 60)}"`);
      if (args.path) bits.push(`in ${basename(args.path)}`);
      return bits.length ? `Grep ${bits.join(' ')}` : 'Grep';
    }
    if (tool === 'Bash') {
      const cmd = args.command || args.cmd || args.script;
      return cmd ? `Bash ${clip(cmd, 120)}` : 'Bash';
    }
    if (tool === 'Task') {
      return args.description ? `Task ${clip(args.description, 100)}` : 'Task';
    }
    const firstKey = Object.keys(args)[0];
    if (firstKey) {
      return `${tool} ${clip(String(args[firstKey]), 100)}`;
    }
    return tool;
  }

  function summarizeContentBlocks(content) {
    if (!Array.isArray(content)) return '';
    const parts = [];
    content.forEach((block) => {
      if (!block || typeof block !== 'object') return;
      const blockType = String(block.type || '').trim();
      if (blockType === 'text' && block.text) {
        parts.push(clip(block.text));
        return;
      }
      if (blockType === 'tool_use') {
        parts.push(formatToolInput(block.name, block.input));
        return;
      }
      if (blockType === 'tool_result') {
        const body = typeof block.content === 'string'
          ? block.content
          : Array.isArray(block.content)
            ? block.content.filter((b) => b && b.type === 'text').map((b) => b.text).join('\n')
            : '';
        const size = body ? ` (${body.length} chars)` : '';
        parts.push(`tool result${size}${body ? `: ${clip(body, 120)}` : ''}`);
      }
    });
    return parts.filter(Boolean).join(' | ');
  }

  function contextRiskSuffix(step) {
    const obs = step && step.context_obs && typeof step.context_obs === 'object' ? step.context_obs : null;
    if (!obs) return '';
    const risk = String(obs.risk || '').trim();
    const stepChars = Number(obs.step_chars || 0);
    const fill = Number(obs.fill_pct || 0);
    if (risk === 'critical') return ` ⚠ context critical (${stepChars} chars, ${fill}% fill)`;
    if (risk === 'warn') return ` ⚠ context risk (${stepChars} chars, ${fill}% fill)`;
    if (stepChars >= 8000) return ` (${stepChars} chars)`;
    return '';
  }

  function summarizeStep(step) {
    if (!step || typeof step !== 'object') return 'step';
    const raw = step.raw && typeof step.raw === 'object' ? step.raw : step;
    const type = String(step.type || raw.type || 'event').trim() || 'event';

    if (type === 'assistant') {
      const msg = raw.message && typeof raw.message === 'object' ? raw.message : raw;
      const summary = summarizeContentBlocks(msg.content);
      if (summary) return summary + contextRiskSuffix(step);
      return 'assistant' + contextRiskSuffix(step);
    }

    if (type === 'user') {
      const msg = raw.message && typeof raw.message === 'object' ? raw.message : raw;
      const summary = summarizeContentBlocks(msg.content);
      if (summary) return summary + contextRiskSuffix(step);
      const text = typeof msg.content === 'string' ? msg.content : raw.content;
      if (text) return clip(text) + contextRiskSuffix(step);
      return 'user' + contextRiskSuffix(step);
    }

    if (type === 'system') {
      const subtype = raw.subtype || raw.system_subtype;
      if (subtype === 'context_pressure') {
        const fill = raw.context_fill_pct != null ? ` (${raw.context_fill_pct}% fill)` : '';
        return `context pressure${fill}: ${clip(raw.message || CONTEXT_PRESSURE_NUDGE, 160)}`;
      }
      return subtype ? `system ${subtype}` : 'system';
    }

    if (type === 'tool_use') {
      return formatToolInput(raw.name, raw.input);
    }

    if (type === 'tool_result') {
      const body = typeof raw.content === 'string' ? raw.content : '';
      return body ? `tool result: ${clip(body, 160)}` : 'tool result';
    }

    if (type === 'result') {
      return clip(String(raw.result || 'result'), PREVIEW_MAX) || 'result';
    }

    if (type === 'context_compaction_degenerate') {
      return `⚠ compaction lost the task: ${clip(raw.message || 'summary kept no record of the request', 160)}`;
    }

    if (type === 'context_pressure') {
      const msg = raw.message || CONTEXT_PRESSURE_NUDGE;
      const fill = raw.context_fill_pct != null ? ` (${raw.context_fill_pct}% fill)` : '';
      return `context pressure${fill}: ${clip(msg, 160)}`;
    }

    return type + contextRiskSuffix(step);
  }

  function ensurePanel(correlationId, doc) {
    const anchor = resolveAnchor(doc);
    if (!anchor) return null;
    const panelId = `claude-live-${correlationId}`;
    let panel = (doc || document).getElementById(panelId);
    if (panel) return panel;
    panel = (doc || document).createElement('div');
    panel.id = panelId;
    panel.className = 'agent-live-trace claude-live-trace is-streaming';
    panel.dataset.correlationId = String(correlationId);
    const heading = (doc || document).createElement('div');
    heading.className = 'agent-live-trace__heading';
    heading.textContent = 'FCC harness (live)';
    panel.appendChild(heading);
    const steps = (doc || document).createElement('div');
    steps.className = 'agent-live-trace__steps';
    panel.appendChild(steps);
    anchor.appendChild(panel);
    return panel;
  }

  function formatHarnessHeading(stepCount, live) {
    const suffix = stepCount === 1 ? '' : 's';
    if (live) {
      return stepCount
        ? `FCC harness (live) · ${stepCount} step${suffix}`
        : 'FCC harness (live)';
    }
    return stepCount
      ? `FCC harness · ${stepCount} step${suffix}`
      : 'FCC harness';
  }

  function appendLiveClaudeStep(correlationId, step, doc) {
    if (!correlationId || !step || _finalizedTraces.has(correlationId)) return;
    const count = (_stepCounts.get(correlationId) || 0) + 1;
    _stepCounts.set(correlationId, count);
    const anchor = resolveAnchor(doc);
    if (!anchor) return;
    const place = global.OrionChatScroll.before(anchor);   // before the panel is added
    const panel = ensurePanel(correlationId, doc);
    if (!panel) return;
    const host = panel.querySelector('.agent-live-trace__steps');
    if (!host) return;
    const stepsPlace = global.OrionChatScroll.before(host);
    const row = (doc || document).createElement('div');
    const risk = step && step.context_obs && step.context_obs.risk;
    row.className = risk === 'critical' || risk === 'warn'
      ? 'agent-live-trace__step agent-live-trace__step--context-risk'
      : 'agent-live-trace__step';
    row.textContent = `#${count - 1} ${summarizeStep(step)}`;
    host.appendChild(row);
    stepsPlace.settle();
    const heading = panel.querySelector('.agent-live-trace__heading');
    if (heading) {
      heading.textContent = formatHarnessHeading(count, true);
    }
    place.settle();
  }

  function finalizeLiveClaudeTrace(correlationId, doc, beforeEl) {
    if (!correlationId) return null;
    const root = doc || (typeof document !== 'undefined' ? document : null);
    if (!root || typeof root.getElementById !== 'function') return null;
    const panelId = `claude-live-${correlationId}`;
    const panel = root.getElementById(panelId);
    if (!panel) return null;

    if (beforeEl) _finalizedTraces.add(correlationId);
    panel.classList.remove('is-streaming');
    panel.classList.add('is-complete');

    const heading = panel.querySelector('.agent-live-trace__heading');
    if (heading) {
      heading.textContent = formatHarnessHeading(_stepCounts.get(correlationId) || 0, false);
    }

    // With a message to pin to, the card leaves the transcript: the caller
    // turns it into a hover button that reopens it in a modal. Without one the
    // finished card stays inline where it streamed.
    if (beforeEl && panel.parentNode) {
      panel.parentNode.removeChild(panel);
    }

    return panel;
  }

  global.appendLiveClaudeStep = appendLiveClaudeStep;
  global.finalizeLiveClaudeTrace = finalizeLiveClaudeTrace;
  global.OrionClaudeTrace = { appendLiveClaudeStep, finalizeLiveClaudeTrace, summarizeStep };
})(typeof window !== 'undefined' ? window : globalThis);
