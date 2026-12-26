(function (global) {
  // Correlation ids whose card was already pinned to a message; late steps must not resurrect an inline card.
  const _finalizedTraces = new Set();
  const LIVE_ANCHOR_ID = 'conversation';
  const PREVIEW_MAX = 240;
  const CONTEXT_PRESSURE_NUDGE = 'Context nearly full — answer from what you have; no more tools.';
  const PARENT_TOOLS = { Agent: true, Task: true };
  // One opened step. Longer than nearly every real one; it keeps a huge tool result from sitting in the page.
  const DETAIL_MAX = 100000;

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

  function rawOf(step) {
    if (!step || typeof step !== 'object') return {};
    return step.raw && typeof step.raw === 'object' ? step.raw : step;
  }

  function contentOf(step) {
    const raw = rawOf(step);
    const msg = raw.message && typeof raw.message === 'object' ? raw.message : raw;
    return Array.isArray(msg.content) ? msg.content : [];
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
    if (tool === 'Task' || tool === 'Agent') {
      return args.description ? `${tool} ${clip(args.description, 100)}` : tool;
    }
    const firstKey = Object.keys(args)[0];
    if (firstKey) {
      return `${tool} ${clip(String(args[firstKey]), 100)}`;
    }
    return tool;
  }

  function toolResultBody(block) {
    if (!block) return '';
    if (typeof block.content === 'string') return block.content;
    if (Array.isArray(block.content)) {
      return block.content.filter((b) => b && b.type === 'text').map((b) => b.text).join('\n');
    }
    return '';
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
      if (blockType === 'thinking' && block.thinking) {
        parts.push(`thinking (${String(block.thinking).length} chars): ${clip(block.thinking, 120)}`);
        return;
      }
      if (blockType === 'tool_use') {
        parts.push(formatToolInput(block.name, block.input));
        return;
      }
      if (blockType === 'tool_result') {
        const body = toolResultBody(block);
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
    const raw = rawOf(step);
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
      if (raw.description) {
        const label = subtype ? `system ${subtype}` : 'system';
        return `${label}: ${clip(raw.description, 100)}`;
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

    if (type === 'tool_progress') {
      const name = raw.tool_name || 'tool';
      const desc = raw.description ? ` ${clip(raw.description, 100)}` : '';
      const elapsed = raw.elapsed_time_seconds != null ? ` · ${raw.elapsed_time_seconds}s` : '';
      return `${name}${desc}${elapsed}`;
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

  function pretty(value) {
    if (value == null) return '';
    if (typeof value === 'string') return value;
    try {
      return JSON.stringify(value, null, 2);
    } catch (err) {
      return String(value);
    }
  }

  function detailStep(step) {
    if (!step || typeof step !== 'object') return '';
    const raw = rawOf(step);
    const type = String(step.type || raw.type || 'event').trim() || 'event';
    const parts = [];

    contentOf(step).forEach((block) => {
      if (!block || typeof block !== 'object') return;
      const blockType = String(block.type || '').trim();
      if (blockType === 'text' && block.text) {
        parts.push(String(block.text));
        return;
      }
      if (blockType === 'thinking' && block.thinking) {
        parts.push(String(block.thinking));
        return;
      }
      if (blockType === 'tool_use') {
        parts.push(String(block.name || 'tool'));
        if (block.input != null) parts.push(pretty(block.input));
        return;
      }
      if (blockType === 'tool_result') {
        const body = toolResultBody(block);
        parts.push(body || 'tool result');
      }
    });

    if (!parts.length) {
      if (type === 'tool_use') {
        parts.push(String(raw.name || 'tool'));
        if (raw.input != null) parts.push(pretty(raw.input));
      } else if (type === 'tool_result') {
        parts.push(typeof raw.content === 'string' ? raw.content : pretty(raw.content));
      } else if (type === 'tool_progress') {
        parts.push([raw.tool_name, raw.description, raw.elapsed_time_seconds != null ? `${raw.elapsed_time_seconds}s` : '']
          .filter(Boolean).join(' · '));
      } else if (type === 'result') {
        parts.push(String(raw.result || ''));
      } else if (typeof raw.message === 'string' && raw.message) {
        parts.push(raw.message);
      } else if (typeof raw.content === 'string' && raw.content) {
        parts.push(raw.content);
      } else if (raw.description) {
        parts.push(String(raw.description));
      } else {
        parts.push(summarizeStep(step));
      }
    }

    const suffix = contextRiskSuffix(step).trim();
    if (suffix) parts.push(suffix);
    const text = parts.filter(Boolean).join('\n\n');
    return text.length <= DETAIL_MAX
      ? text
      : `${text.slice(0, DETAIL_MAX)}…(+${text.length - DETAIL_MAX} chars)`;
  }

  function parentToolUseId(step) {
    const raw = rawOf(step);
    if (raw.parent_tool_use_id) return String(raw.parent_tool_use_id);
    const subtype = String(raw.subtype || raw.system_subtype || '');
    if (subtype.indexOf('task_') === 0 && raw.tool_use_id) return String(raw.tool_use_id);
    return '';
  }

  function parentToolIds(step) {
    const ids = [];
    contentOf(step).forEach((block) => {
      if (!block || typeof block !== 'object') return;
      if (block.type === 'tool_use' && PARENT_TOOLS[block.name] && block.id) {
        ids.push(String(block.id));
      }
    });
    const raw = rawOf(step);
    if (raw.type === 'tool_use' && PARENT_TOOLS[raw.name] && raw.id) {
      ids.push(String(raw.id));
    }
    return ids;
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
    panel.dataset.stepCount = '0';
    panel._parentRows = {};
    panel._orphans = {};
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

  function childrenHost(row, doc) {
    let host = row.querySelector('.agent-live-trace__children');
    if (host) return host;
    host = (doc || document).createElement('div');
    host.className = 'agent-live-trace__children';
    row.appendChild(host);
    return host;
  }

  function adoptOrphans(panel, toolId, parentRow, doc) {
    const waiting = (panel._orphans && panel._orphans[toolId]) || [];
    if (!waiting.length) return;
    const host = childrenHost(parentRow, doc);
    waiting.forEach((row) => host.appendChild(row));
    panel._orphans[toolId] = [];
  }

  function appendNote(host, text, doc) {
    const note = (doc || document).createElement('div');
    note.className = 'agent-live-trace__note';
    note.textContent = text;
    host.appendChild(note);
  }

  function missingText(from, to) {
    const count = to - from + 1;
    return count === 1
      ? `Step #${from} is not in this card.`
      : `Steps #${from} to #${to} are not in this card (${count} steps).`;
  }

  function runAgainText(attempt) {
    return attempt
      ? `Attempt ${attempt}: steps count from #0 again.`
      : 'The turn ran again: steps count from #0 again.';
  }

  // The row number is the motor's own step_index, the one orion_turn_step stores, so it can be quoted.
  // Steps can be lost on the way here (a full relay queue, a socket that was down, a page loaded
  // mid-turn): say which numbers are missing. A new attempt at the same message counts from #0 again.
  function placeInTurn(panel, host, frame, doc) {
    const stepIndex = frame && Number.isInteger(frame.step_index) && frame.step_index >= 0
      ? frame.step_index : null;
    if (stepIndex === null) return Number(panel.dataset.stepCount || 0);
    const attemptId = String(frame.attempt_correlation_id || '');
    let next = panel._nextIndex || 0;
    const newAttempt = panel._attemptId !== undefined && panel._attemptId !== attemptId;
    // Within one run the numbers only rise, so a lower one is a rerun, also when its #0 was lost.
    if (newAttempt || stepIndex < next) {
      appendNote(host, runAgainText(newAttempt && frame.attempt), doc);
      next = 0;
    }
    if (stepIndex > next) appendNote(host, missingText(next, stepIndex - 1), doc);
    panel._attemptId = attemptId;
    panel._nextIndex = Math.max(next, stepIndex + 1);
    return stepIndex;
  }

  function makeStepRow(step, index, doc) {
    const root = doc || document;
    const row = root.createElement('div');
    const risk = step && step.context_obs && step.context_obs.risk;
    row.className = risk === 'critical' || risk === 'warn'
      ? 'agent-live-trace__step agent-live-trace__step--context-risk'
      : 'agent-live-trace__step';
    row.dataset.stepIndex = String(index);
    const parentId = parentToolUseId(step);
    if (parentId) row.dataset.parentToolUseId = parentId;

    const line = root.createElement('div');
    line.className = 'agent-live-trace__step-line';
    line.textContent = `#${index} ${summarizeStep(step)}`;
    row.appendChild(line);

    const detail = root.createElement('pre');
    detail.className = 'agent-live-trace__step-detail';
    detail.textContent = detailStep(step);
    row.appendChild(detail);
    bindStepRow(row);
    return row;
  }

  function bindStepRow(row) {
    if (!row || row._traceBound) return;
    row._traceBound = true;
    const detail = row.querySelector('.agent-live-trace__step-detail');
    if (detail) {
      detail.addEventListener('click', (event) => {
        if (event && typeof event.stopPropagation === 'function') event.stopPropagation();
      });
    }
    row.addEventListener('click', (event) => {
      if (event && typeof event.stopPropagation === 'function') event.stopPropagation();
      if (row.classList && typeof row.classList.toggle === 'function') {
        row.classList.toggle('is-open');
      }
    });
  }

  function bindLiveClaudeTracePanel(panel) {
    if (!panel || typeof panel.querySelectorAll !== 'function') return panel;
    panel.querySelectorAll('.agent-live-trace__step').forEach(bindStepRow);
    return panel;
  }

  // frame: the websocket frame the step came in (step_index, attempt, attempt_correlation_id).
  function appendLiveClaudeStep(correlationId, step, doc, frame) {
    if (!correlationId || !step || _finalizedTraces.has(correlationId)) return;
    const anchor = resolveAnchor(doc);
    if (!anchor) return;
    const place = global.OrionChatScroll.before(anchor);   // before the panel is added
    const panel = ensurePanel(correlationId, doc);
    if (!panel) return;
    const host = panel.querySelector('.agent-live-trace__steps');
    if (!host) return;
    const stepsPlace = global.OrionChatScroll.before(host);
    const index = placeInTurn(panel, host, frame, doc);
    panel.dataset.stepCount = String(Number(panel.dataset.stepCount || 0) + 1);
    const row = makeStepRow(step, index, doc);
    const storedTurn = (frame && frame.attempt_correlation_id) || correlationId;
    row.querySelector('.agent-live-trace__step-line').title = `turn ${storedTurn} step ${index}`;
    const parentId = parentToolUseId(step);
    const parentRow = parentId && panel._parentRows ? panel._parentRows[parentId] : null;
    if (parentRow) {
      childrenHost(parentRow, doc).appendChild(row);
    } else if (parentId) {
      panel._orphans[parentId] = panel._orphans[parentId] || [];
      panel._orphans[parentId].push(row);
      host.appendChild(row);
    } else {
      host.appendChild(row);
    }
    parentToolIds(step).forEach((id) => {
      panel._parentRows[id] = row;
      adoptOrphans(panel, id, row, doc);
    });
    stepsPlace.settle();
    const heading = panel.querySelector('.agent-live-trace__heading');
    if (heading) {
      heading.textContent = formatHarnessHeading(Number(panel.dataset.stepCount || 0), true);
    }
    place.settle();
  }

  // finalFrame: the reply's harness_step_count, attempt and attempt_correlation_id, to name steps lost at the end.
  function finalizeLiveClaudeTrace(correlationId, doc, beforeEl, finalFrame) {
    if (!correlationId) return null;
    const root = doc || (typeof document !== 'undefined' ? document : null);
    if (!root || typeof root.getElementById !== 'function') return null;
    const panelId = `claude-live-${correlationId}`;
    const panel = root.getElementById(panelId);
    if (!panel) return null;

    if (beforeEl) _finalizedTraces.add(correlationId);
    const total = finalFrame && finalFrame.harness_step_count;
    const host = panel.querySelector('.agent-live-trace__steps');
    if (host && Number.isInteger(total) && panel._nextIndex !== undefined) {
      const sameAttempt = panel._attemptId === String(finalFrame.attempt_correlation_id || '');
      const next = sameAttempt ? panel._nextIndex : 0;
      if (!sameAttempt) appendNote(host, runAgainText(finalFrame.attempt), doc);
      if (total > next) appendNote(host, missingText(next, total - 1), doc);
      panel._nextIndex = Math.max(next, total);
      panel._attemptId = String(finalFrame.attempt_correlation_id || '');
    }
    panel.classList.remove('is-streaming');
    panel.classList.add('is-complete');

    const heading = panel.querySelector('.agent-live-trace__heading');
    if (heading) {
      heading.textContent = formatHarnessHeading(panel.querySelectorAll('.agent-live-trace__step').length, false);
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
  global.bindLiveClaudeTracePanel = bindLiveClaudeTracePanel;
  global.OrionClaudeTrace = {
    appendLiveClaudeStep,
    finalizeLiveClaudeTrace,
    summarizeStep,
    bindLiveClaudeTracePanel,
  };
})(typeof window !== 'undefined' ? window : globalThis);
