(function (global) {
  // Fluid: Orion answers a message shortly first, and may go on thinking. The deeper reply is a second bubble that
  // names the first one (parent_correlation_id). Whether it changes what the first said is Orion's judge's own answer
  // (revises_parent), never a comparison of the two texts here.
  // docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md
  const REVISED = 'Orion revised this';
  const DEEPER = 'after thinking further';
  const CORRECTS = 'after thinking further: this corrects the first answer';    // the first bubble is not on this page

  // Hub says on connection_ready whether it answers Fluid. Not offered: the entry is not in the picker at all.
  function offerFluid(select, offered) {
    if (!select) return false;
    const entry = Array.from(select.options).find((option) => option.value === 'fluid');
    if (offered && !entry) {
      const option = select.ownerDocument.createElement('option');
      option.value = 'fluid';
      option.textContent = 'Fluid';
      select.insertBefore(option, select.options[1] || null);
    }
    if (offered || !entry) return false;
    const wasChosen = select.value === 'fluid';
    entry.remove();
    if (wasChosen) select.value = 'orion';
    return wasChosen;
  }

  // The mode this message is sent with. Fluid is Orion mode in everything but the short answer first.
  function sendMode(pickedMode, payloadMode) {
    return pickedMode === 'fluid' && payloadMode === 'orion' ? 'fluid' : payloadMode;
  }

  function replyNode(container, correlationId) {
    const id = String(correlationId || '').trim();
    if (!container || !id) return null;
    return Array.from(container.children).find((node) => node.dataset && node.dataset.replyTo === id) || null;
  }

  function note(node, text) {
    if (!node || node.dataset.replyNote === text) return;
    node.dataset.replyNote = text;
    const line = node.ownerDocument.createElement('p');
    line.className = 'text-xs text-gray-400';
    line.dataset.replyNoteLine = '1';
    line.textContent = text;
    node.appendChild(line);
  }

  // Called for each reply bubble with the frame it came from.
  function settle(container, node, frame) {
    if (!node || !frame || !frame.correlation_id) return;
    node.dataset.replyTo = String(frame.correlation_id);
    if (!frame.parent_correlation_id) return;
    const first = replyNode(container, frame.parent_correlation_id);
    const revised = frame.revises_parent === true;
    note(node, revised && !first ? CORRECTS : DEEPER);
    if (revised) note(first, REVISED);
  }

  const api = { offerFluid, sendMode, replyNode, settle, REVISED, DEEPER, CORRECTS };
  global.OrionThinTurn = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
