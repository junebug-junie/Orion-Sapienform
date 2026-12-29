const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

test("wonder.html links wonder.js and wonder.js uses textContent without innerHTML", () => {
  const htmlPath = path.resolve(__dirname, "../../templates/wonder.html");
  const jsPath = path.resolve(__dirname, "./wonder.js");
  const html = fs.readFileSync(htmlPath, "utf8");
  const js = fs.readFileSync(jsPath, "utf8");

  assert.match(html, /\/static\/js\/wonder\.js\?v=\{\{HUB_UI_ASSET_VERSION\}\}/);
  assert.match(html, /id="wonderStands"/);
  assert.match(html, /id="wonderPages"/);
  assert.match(html, /id="wonderSittings"/);
  assert.doesNotMatch(js, /innerHTML/, "wonder.js must render Orion's words with textContent only");
  assert.match(js, /\/api\/wonder\/sittings\//);
  assert.match(js, /DISPUTED/);
});
