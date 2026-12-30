const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const app = fs.readFileSync(path.join(__dirname, 'app.js'), 'utf8');
const between = (from, to) => app.slice(app.indexOf(from), app.indexOf(to, app.indexOf(from)));

// The real function out of app.js, with the page around it left empty.
function pick(modeKey) {
  const select = { value: '' };
  const source = between('const HUB_MODE_SPECS = {', 'function hubModeSpec(') + between('function applyHubModeSelection(', '\n  }\n') + '\n  }';
  const run = new Function('hubModeSelect', 'modeKey', `
    let currentMode; let modeVerbOverride; let chatQuickVariant;
    const window = globalThis; const refreshVisionCapability = undefined;
    const quiet = () => {};
    const syncHubPairButtons = quiet; const setRecallProfileAutoState = quiet; const updateStatus = quiet;
    ${source}
    applyHubModeSelection(modeKey, { silent: true });
    return currentMode;`);
  return { mode: run(select, modeKey), picker: select.value };
}

test('a stored mode that is gone falls back to Orion mode, in the picker too', () => {
  for (const gone of ['fluid', 'constructor', '', null]) assert.deepEqual(pick(gone), { mode: 'orion', picker: 'orion' });
  assert.deepEqual(pick('agent'), { mode: 'agent', picker: 'agent' });
});
