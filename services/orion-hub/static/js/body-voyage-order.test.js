// PR #6059: renderFrame8 read a const eleven lines above its declaration, so every Time view threw a ReferenceError.
// `node --check` accepts that, and the page needs WebGL to run. This reads the source instead: inside each function of
// body-voyage.js, no line may name a const or let that the same function declares further down.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

function usedBeforeDeclared(source) {
  const found = [];
  const lines = source.split('\n');
  let start = -1;
  lines.forEach((line, i) => {
    if (/^ {2}(async )?function \w+\(/.test(line)) start = i;
    if (start < 0 || line !== '  }') return;
    const body = lines.slice(start, i).map((l) => l.replace(/\/\/.*$/, ''));
    body.forEach((l, at) => {
      const m = l.match(/^ {4}(?:const|let) (\w{2,})\b/); // one letter: a callback's parameter as often as not
      if (!m) return;
      const name = new RegExp(`(?<![\\w.'"-])${m[1]}(?![\\w'":-])`);
      const early = body.slice(0, at).findIndex((b) => name.test(b));
      if (early >= 0) found.push(`${m[1]}: used on line ${start + early + 1}, declared on line ${start + at + 1}`);
    });
    start = -1;
  });
  return found;
}

test('the check sees a const used above its declaration', () => {
  const bad = ['  function f(item) {', '    if (late && item) return;', '    const late = 1;', '  }'].join('\n');
  assert.deepEqual(usedBeforeDeclared(bad), ['late: used on line 2, declared on line 3']);
  const good = ['  function f(item) {', '    const late = 1;', '    if (late && item) return;', '  }'].join('\n');
  assert.deepEqual(usedBeforeDeclared(good), []);
});

test('no function of body-voyage.js uses a const before it is declared', () => {
  const source = fs.readFileSync(path.join(__dirname, 'body-voyage.js'), 'utf8');
  assert.ok((source.match(/^ {2}(async )?function \w+\(/gm) || []).length > 20); // it really read functions
  assert.deepEqual(usedBeforeDeclared(source), []);
});

test('renderer keeps labels inside the pane and insets Time cards below their titles', () => {
  const source = fs.readFileSync(path.join(__dirname, 'body-voyage.js'), 'utf8');
  const page = fs.readFileSync(path.join(__dirname, '..', 'inner-sky.html'), 'utf8');
  assert.match(source, /function paneSize\(/);
  assert.match(source, /function clampLabel\(/);
  assert.match(source, /clampLabel\(/);
  assert.match(source, /is-right/);
  assert.match(source, /is-left/);
  assert.match(source, /is-below/);
  assert.match(source, /bav-time-head/);
  assert.match(source, /padTop/);
  assert.match(page, /#bavTimeView/);
  assert.match(source, /renderFrame3\(/);
  assert.match(source, /hostNode/);
  assert.match(source, /SNAPSHOT/);
  assert.match(source, /NOW \$\{compactIso/);
});
