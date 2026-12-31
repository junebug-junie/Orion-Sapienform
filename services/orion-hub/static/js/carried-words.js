/**
 * "Bring someone's words": other people's words that Juniper brings into a chat message, one box per person.
 *
 * She says who said it and whether it is their exact words. Nothing here reads the text to find a name. A box without a name
 * goes out as "not known who", one she did not describe as "not sure". The rules and the stored shape are
 * orion/schemas/carried.py; Hub checks everything again. An ordinary message never touches this file: `take` gives null.
 */
(function (global) {
  'use strict';

  // The same limits as orion/schemas/carried.py. tests/test_carried_words_page.py compares them.
  const LIMITS = { parts: 20, handleChars: 80, textChars: 20000 };
  const PLACES = [
    ['other', 'Somewhere else'], ['reddit', 'Reddit'], ['discord', 'Discord'], ['email', 'Email'],
    ['text', 'Text message'], ['in_person', 'In person'],
  ];
  const HOW = [
    ['not_said', "I'm not sure these are their exact words"], ['own', 'These are their exact words'], ['summary', 'This is a summary'],
  ];
  const HOW_SHORT = { own: 'their exact words', summary: 'a summary', not_said: 'not sure if exact' };

  const NEEDS_LINE = 'Add a line of your own in the message box, so Orion knows why you brought this.';

  // What would stop these parts from being sent, in words for the screen. '' = nothing.
  function problemWith(parts, ownWords) {
    if (!parts.length) return '';
    if (parts.length > LIMITS.parts) return `That is more than ${LIMITS.parts} people. Send some of them in the next message.`;
    const empty = parts.findIndex((p) => !p.text);
    if (empty >= 0) return `Person ${empty + 1} has a name but no words yet.`;
    if (parts.some((p) => p.handle.length > LIMITS.handleChars)) return 'One of the names is too long.';
    if (parts.reduce((n, p) => n + p.text.length, 0) > LIMITS.textChars) {
      return `That is more than ${LIMITS.textChars.toLocaleString('en-US')} characters. Bring a shorter piece.`;
    }
    return String(ownWords || '').trim() ? '' : NEEDS_LINE;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function select(options, label) {
    const node = el('select', 'cw-field');
    node.setAttribute('aria-label', label);
    options.forEach(([value, text]) => {
      const option = el('option', '', text);
      option.value = value;
      node.appendChild(option);
    });
    return node;
  }

  // The parts under her message in the conversation. Takes what the page sent or what Hub stored. Text only, never markup.
  function buildStrip(carried) {
    const parts = carried && Array.isArray(carried.parts) ? carried.parts : [];
    if (!parts.length) return null;
    const strip = el('div', 'cw-strip');
    parts.forEach((part) => {
      let who = part.speaker || (part.handle ? `${part.platform}:${part.handle}` : 'unknown');
      if (who === 'unknown') who = 'someone, not known who';
      const box = el('div', 'cw-part');
      box.appendChild(el('div', 'cw-who', `You brought words from ${who.replace(/^other:/, '')} (${HOW_SHORT[part.words] || HOW_SHORT.not_said})`));
      box.appendChild(el('div', 'cw-text', String(part.text || '')));
      strip.appendChild(box);
    });
    return strip;
  }

  function createController({ button, panel, ownWords, orionMode }) {
    let supported = false;
    const rows = el('div', 'cw-rows');
    const status = el('div', 'cw-status');
    status.setAttribute('role', 'status');

    const read = () => Array.from(rows.children).map((row) => ({
      platform: row.querySelector('[data-cw="place"]').value,
      handle: row.querySelector('[data-cw="name"]').value.trim(),
      words: row.querySelector('[data-cw="how"]').value,
      text: row.querySelector('[data-cw="text"]').value.trim(),
    })).filter((p) => p.handle || p.text);    // an untouched box is not a person

    const say = (text) => { status.textContent = text || ''; };
    const isOpen = () => !panel.classList.contains('hidden');

    function addRow() {
      const before = rows.lastElementChild;
      const row = el('div', 'cw-row');
      const name = el('input', 'cw-field');
      name.type = 'text';
      name.placeholder = "Who said it? Leave empty if you don't know";
      name.setAttribute('aria-label', 'Who said it');
      name.autocapitalize = 'off';
      name.autocomplete = 'off';
      name.spellcheck = false;
      name.dataset.cw = 'name';
      const place = select(PLACES, 'Where they said it');
      place.dataset.cw = 'place';
      if (before) place.value = before.querySelector('[data-cw="place"]').value;    // the next person is mostly from the same thread
      const how = select(HOW, 'Are these their exact words');
      how.dataset.cw = 'how';
      const text = el('textarea', 'cw-field cw-words');
      text.placeholder = 'Paste their words here';
      text.setAttribute('aria-label', 'Their words');
      text.rows = 3;
      text.dataset.cw = 'text';
      const out = el('button', 'cw-button', 'Take out');
      out.type = 'button';
      out.addEventListener('click', () => {
        row.remove();
        say('');
        if (!rows.children.length) close();
      });
      [name, place, how, text, out].forEach((node) => row.appendChild(node));
      row.addEventListener('input', () => say(''));
      rows.appendChild(row);
      return row;
    }

    function open() {
      if (!rows.children.length) addRow();
      panel.classList.remove('hidden');
      button.setAttribute('aria-expanded', 'true');
      rows.lastElementChild.querySelector('[data-cw="name"]').focus();
    }

    // Closing hides nothing that would still be sent: a panel with words in it stays open.
    function close() {
      if (read().length) {
        say('These words go with your next message. Take them out first to close this.');
        return;
      }
      clear();
    }

    function clear() {
      rows.textContent = '';
      say('');
      panel.classList.add('hidden');
      button.setAttribute('aria-expanded', 'false');
    }

    const add = el('button', 'cw-button', 'Add another person');
    add.type = 'button';
    add.addEventListener('click', () => addRow().querySelector('[data-cw="name"]').focus());
    const shut = el('button', 'cw-button', 'Close');
    shut.type = 'button';
    shut.addEventListener('click', close);
    const foot = el('div', 'cw-foot');
    [add, shut].forEach((node) => foot.appendChild(node));
    panel.textContent = '';
    [el('div', 'cw-head', "Someone else's words. Orion is told they are not yours."), rows, status, foot].forEach((n) => panel.appendChild(n));
    button.addEventListener('click', () => (isOpen() ? close() : open()));

    return {
      // Hub says on connecting whether it can keep them. Words already typed stay on screen when it goes away.
      setSupported(on) {
        supported = Boolean(on);
        button.classList.toggle('hidden', !supported && !read().length);
      },
      pending: () => read().length,
      say,
      // False: the message must stay in the box, and the panel says why.
      ready(text) {
        const parts = read();
        if (!parts.length) return true;
        let why = problemWith(parts, text === undefined ? ownWords() : text);
        if (!supported) why = 'Hub cannot keep these right now. Wait for the connection, or take them out.';
        else if (!orionMode()) why = 'Only a message to Orion can bring these. Choose Orion or Agent mode.';
        say(why);
        return !why;
      },
      // What goes into the message, and the panel is empty again. null: nothing was brought.
      take() {
        const parts = read();
        clear();
        return parts.length ? { parts } : null;
      },
    };
  }

  const api = { createController, buildStrip, problemWith, LIMITS, PLACES, HOW };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.CarriedWords = api;
})(typeof window !== 'undefined' ? window : globalThis);
