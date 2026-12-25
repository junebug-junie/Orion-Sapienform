// See action.yml. The runner sets STATE_<name> for `post` from what `main` wrote to GITHUB_STATE.
const { execFileSync } = require("child_process");
const fs = require("fs");

// -uall: every file by name, not one line for a new folder. -z: names as they are, without quotes.
function changed() {
  const out = execFileSync("git", ["status", "--porcelain", "-uall", "--no-renames", "-z"], {
    cwd: process.env.GITHUB_WORKSPACE,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  return out.split("\0").filter(Boolean);
}

const before = process.env.STATE_before;
if (before === undefined) {
  fs.appendFileSync(process.env.GITHUB_STATE, `before=${JSON.stringify(changed())}\n`);
} else {
  const known = new Set(JSON.parse(before));
  const left = changed().filter((line) => !known.has(line));
  if (left.length) {
    console.log(`::error::this job left ${left.length} file(s) in the checkout. A test must write to tmp_path.`);
    for (const line of left.slice(0, 50)) console.log(JSON.stringify(line));
    process.exitCode = 1;
  } else {
    console.log("the checkout is as clean as before the job's steps");
  }
}
