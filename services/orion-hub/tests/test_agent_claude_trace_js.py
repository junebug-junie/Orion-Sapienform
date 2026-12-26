"""Gate: agent-claude live trace panel summarizes tool/file steps."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB = REPO_ROOT / "services" / "orion-hub"
TRACE_JS = HUB / "static" / "js" / "agent-claude-trace.js"
SCROLL_JS = HUB / "static" / "js" / "chat-scroll.js"

# Minimal DOM for appendLiveClaudeStep: conversation anchor, class lookup, click.
FAKE_DOM = r"""
function classSet(node) {
  return String(node.className || "").split(/\s+/).filter(Boolean);
}
function el(tag) {
  const node = {
    tag, children: [], dataset: {}, style: {}, handlers: {},
    className: "", id: "", parentNode: null, _text: "",
    appendChild(c) {
      if (c.parentNode) c.parentNode.children = c.parentNode.children.filter((x) => x !== c);
      c.parentNode = node;
      node.children.push(c);
      return c;
    },
    removeChild(c) {
      node.children = node.children.filter((x) => x !== c);
      c.parentNode = null;
      return c;
    },
    addEventListener(k, f) {
      node.handlers[k] = node.handlers[k] || [];
      node.handlers[k].push(f);
    },
    click() {
      let stopped = false;
      const ev = { target: node, stopPropagation() { stopped = true; } };
      let cur = node;
      while (cur) {
        (cur.handlers.click || []).forEach((f) => f(ev));
        if (stopped) break;
        cur = cur.parentNode;
      }
    },
    cloneNode(deep) {
      const copy = el(node.tag);
      copy.className = node.className;
      copy.id = node.id;
      copy.dataset = Object.assign({}, node.dataset);
      copy._text = node._text;
      if (deep) node.children.forEach((c) => copy.appendChild(c.cloneNode(true)));
      return copy;
    },
    querySelector(sel) { return node.querySelectorAll(sel)[0] || null; },
    querySelectorAll(sel) {
      const out = [];
      const want = String(sel || "").replace(/^\./, "");
      function walk(n) {
        n.children.forEach((c) => {
          if (classSet(c).includes(want) || c.tag === sel) out.push(c);
          walk(c);
        });
      }
      walk(node);
      return out;
    },
    set textContent(v) { node._text = String(v); node.children = []; },
    get textContent() {
      if (node.children.length) return node.children.map((c) => c.textContent).join("");
      return node._text;
    },
    clientHeight: 400, scrollHeight: 400, scrollTop: 0,
    getBoundingClientRect() { return { top: 0, bottom: 400 }; },
  };
  node.classList = {
    add(c) { if (!classSet(node).includes(c)) node.className = (node.className + " " + c).trim(); },
    remove(c) { node.className = classSet(node).filter((x) => x !== c).join(" "); },
    toggle(c, force) {
      const on = force == null ? !classSet(node).includes(c) : !!force;
      if (on) node.classList.add(c); else node.classList.remove(c);
      return on;
    },
    contains(c) { return classSet(node).includes(c); },
  };
  return node;
}
const conversation = el("div");
conversation.id = "conversation";
const registry = { conversation };
const doc = {
  createElement: el,
  getElementById(id) {
    if (registry[id]) return registry[id];
    function walk(n) {
      if (n.id === id) return n;
      for (const c of n.children) { const hit = walk(c); if (hit) return hit; }
      return null;
    }
    return walk(conversation);
  },
};
function stepRows(panel) { return panel.querySelectorAll(".agent-live-trace__step"); }
function topRows(panel) {
  const host = panel.querySelector(".agent-live-trace__steps");
  return host ? host.children.filter((c) => classSet(c).includes("agent-live-trace__step")) : [];
}
"""


def _node(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (
        FAKE_DOM
        + f"require({json.dumps(str(SCROLL_JS))});"
        + f"require({json.dumps(str(TRACE_JS))});"
        + "const api = globalThis.OrionClaudeTrace;\n"
        + "(function () { const out = (function () {"
        + body
        + "})(); process.stdout.write(JSON.stringify(out)); })();"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_agent_claude_trace_summarizes_tool_use_and_results() -> None:
    source = TRACE_JS.read_text(encoding="utf-8")
    assert "function formatToolInput(name, input)" in source
    assert "function summarizeContentBlocks(content)" in source
    assert "tool result" in source
    assert "appendLiveClaudeStep" in source
    assert "finalizeLiveClaudeTrace" in source
    assert "summarizeStep" in source
    assert "bindLiveClaudeTracePanel" in source
    assert "function finalizeLiveClaudeTrace" in source
    assert "anchor.appendChild(panel)" in source
    assert "insertBefore(panel, anchor.firstChild)" not in source
    assert "basename(path)" in source
    assert "Grep" in source
    assert "Bash" in source


def test_degenerate_compaction_step_renders_a_warning() -> None:
    """Runs the real summarizeStep via node on the step the motor emits."""
    import json
    import shutil
    import subprocess

    import pytest

    from orion.fcc.context_budget import build_degenerate_compaction_step

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = (
        f"require({json.dumps(str(TRACE_JS))});"
        f"process.stdout.write(globalThis.OrionClaudeTrace.summarizeStep({json.dumps(build_degenerate_compaction_step())}));"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("⚠ compaction lost the task:")


LONG_BASH = (
    "docker inspect orion-athena-hub --format "
    "'started={{.State.StartedAt}} restarts={{.RestartCount}} policy={{.HostConfig.RestartPolicy.Name}}'"
)
AGENT_PROMPT = (
    "Verify each claim with actual commands run NOW, and flag anything wrong or overstated. "
    "Report per claim: CONFIRMED / WRONG / OVERSTATED."
)


def test_clicking_a_bash_step_shows_the_full_command() -> None:
    """The live row stays a one-liner; a click opens the command the motor actually ran."""
    out = _node(
        f"""
        const cmd = {json.dumps(LONG_BASH)};
        api.appendLiveClaudeStep("corr-bash", {{
          type: "assistant",
          raw: {{ type: "assistant", message: {{ content: [
            {{ type: "tool_use", id: "call_bash", name: "Bash", input: {{ command: cmd }} }}
          ] }} }}
        }}, doc);
        const panel = doc.getElementById("claude-live-corr-bash");
        const row = stepRows(panel)[0];
        const line = row.querySelector(".agent-live-trace__step-line");
        const detail = row.querySelector(".agent-live-trace__step-detail");
        const beforeOpen = row.classList.contains("is-open");
        row.click();
        return {{
          clipped: (line ? line.textContent : "").indexOf(cmd) === -1,
          opened: row.classList.contains("is-open") && !beforeOpen,
          detail: detail ? detail.textContent : "",
        }};
        """
    )
    assert out["clipped"] is True
    assert out["opened"] is True
    assert LONG_BASH in out["detail"]


def test_clicking_a_tool_result_shows_the_full_body() -> None:
    body = (
        "The file /mnt/orion-fcc/projects/proj_6e5d7d/world.json was written with 1842 bytes of town state, "
        "including the plaza, the river path, and the four houses Juniper asked to keep."
    )
    out = _node(
        f"""
        const body = {json.dumps(body)};
        api.appendLiveClaudeStep("corr-result", {{
          type: "user",
          raw: {{ type: "user", message: {{ content: [
            {{ type: "tool_result", tool_use_id: "call_bash", content: body }}
          ] }} }}
        }}, doc);
        const panel = doc.getElementById("claude-live-corr-result");
        const row = stepRows(panel)[0];
        const line = row.querySelector(".agent-live-trace__step-line");
        row.click();
        const detail = row.querySelector(".agent-live-trace__step-detail");
        return {{
          clipped: (line ? line.textContent : "").indexOf(body) === -1,
          opened: row.classList.contains("is-open"),
          detail: detail ? detail.textContent : "",
        }};
        """
    )
    assert out["clipped"] is True
    assert out["opened"] is True
    assert body in out["detail"]


def test_agent_child_steps_nest_under_the_parent_agent_row() -> None:
    """A subagent prompt and heartbeat stay under the Agent call, not as sibling steps."""
    out = _node(
        f"""
        const prompt = {json.dumps(AGENT_PROMPT)};
        api.appendLiveClaudeStep("corr-agent", {{
          type: "assistant",
          raw: {{ type: "assistant", parent_tool_use_id: null, message: {{ content: [
            {{ type: "tool_use", id: "call_agent", name: "Agent",
              input: {{ description: "Verify Hub stability claims", prompt: prompt, subagent_type: "general-purpose" }} }}
          ] }} }}
        }}, doc);
        api.appendLiveClaudeStep("corr-agent", {{
          type: "user",
          raw: {{ type: "user", parent_tool_use_id: "call_agent", agent_id: "a7923359188914f8a",
            task_description: "Verify Hub stability claims",
            message: {{ content: [{{ type: "text", text: prompt }}] }} }}
        }}, doc);
        api.appendLiveClaudeStep("corr-agent", {{
          type: "tool_progress",
          raw: {{ type: "tool_progress", tool_name: "Agent", heartbeat: true,
            description: "Verify Hub stability claims", parent_tool_use_id: "call_agent",
            elapsed_time_seconds: 30 }}
        }}, doc);
        const panel = doc.getElementById("claude-live-corr-agent");
        const tops = topRows(panel);
        const parent = tops[0];
        const nested = parent ? parent.querySelectorAll(".agent-live-trace__step") : [];
        const line = parent ? parent.querySelector(".agent-live-trace__step-line") : null;
        parent.click();
        const detail = parent ? parent.querySelector(".agent-live-trace__step-detail") : null;
        return {{
          topCount: tops.length,
          nestedCount: nested.length,
          nestedText: nested.map((n) => n.textContent).join(" | "),
          parentLine: line ? line.textContent : "",
          opened: parent ? parent.classList.contains("is-open") : false,
          detail: detail ? detail.textContent : "",
        }};
        """
    )
    assert out["topCount"] == 1
    assert out["nestedCount"] == 2
    assert "Verify Hub stability claims" in out["parentLine"]
    assert "Verify Hub stability claims" in out["nestedText"]
    assert out["opened"] is True
    assert AGENT_PROMPT in out["detail"]


def test_clicking_opened_detail_does_not_close_the_step() -> None:
    out = _node(
        f"""
        const cmd = {json.dumps(LONG_BASH)};
        api.appendLiveClaudeStep("corr-detail", {{
          type: "assistant",
          raw: {{ type: "assistant", message: {{ content: [
            {{ type: "tool_use", id: "call_bash", name: "Bash", input: {{ command: cmd }} }}
          ] }} }}
        }}, doc);
        const row = stepRows(doc.getElementById("claude-live-corr-detail"))[0];
        row.click();
        const detail = row.querySelector(".agent-live-trace__step-detail");
        detail.click();
        return {{ open: row.classList.contains("is-open") }};
        """
    )
    assert out["open"] is True


def test_clicking_a_nested_child_does_not_toggle_the_parent() -> None:
    out = _node(
        f"""
        api.appendLiveClaudeStep("corr-child-click", {{
          type: "assistant",
          raw: {{ type: "assistant", message: {{ content: [
            {{ type: "tool_use", id: "call_agent", name: "Agent",
              input: {{ description: "Verify Hub stability claims", prompt: "check hub" }} }}
          ] }} }}
        }}, doc);
        api.appendLiveClaudeStep("corr-child-click", {{
          type: "user",
          raw: {{ type: "user", parent_tool_use_id: "call_agent",
            message: {{ content: [{{ type: "text", text: "check hub" }}] }} }}
        }}, doc);
        const parent = topRows(doc.getElementById("claude-live-corr-child-click"))[0];
        const child = parent.querySelectorAll(".agent-live-trace__step")[0];
        child.click();
        return {{
          parentOpen: parent.classList.contains("is-open"),
          childOpen: child.classList.contains("is-open"),
        }};
        """
    )
    assert out["parentOpen"] is False
    assert out["childOpen"] is True


def test_task_started_nests_under_the_agent_and_shows_its_description() -> None:
    out = _node(
        """
        api.appendLiveClaudeStep("corr-task", {
          type: "assistant",
          raw: { type: "assistant", message: { content: [
            { type: "tool_use", id: "call_agent", name: "Agent",
              input: { description: "Verify Hub stability claims", prompt: "check hub" } }
          ] } }
        }, doc);
        api.appendLiveClaudeStep("corr-task", {
          type: "system",
          raw: { type: "system", subtype: "task_started",
            tool_use_id: "call_agent", description: "Verify Hub stability claims" }
        }, doc);
        const panel = doc.getElementById("claude-live-corr-task");
        const tops = topRows(panel);
        const nested = tops[0] ? tops[0].querySelectorAll(".agent-live-trace__step") : [];
        const heading = panel.querySelector(".agent-live-trace__heading");
        return {
          topCount: tops.length,
          nestedCount: nested.length,
          nestedLine: nested[0] ? nested[0].querySelector(".agent-live-trace__step-line").textContent : "",
          heading: heading ? heading.textContent : "",
        };
        """
    )
    assert out["topCount"] == 1
    assert out["nestedCount"] == 1
    assert "Verify Hub stability claims" in out["nestedLine"]
    assert "2 steps" in out["heading"]


def test_a_cloned_harness_panel_can_open_a_step_after_rebind() -> None:
    out = _node(
        f"""
        const cmd = {json.dumps(LONG_BASH)};
        api.appendLiveClaudeStep("corr-clone", {{
          type: "assistant",
          raw: {{ type: "assistant", message: {{ content: [
            {{ type: "tool_use", id: "call_bash", name: "Bash", input: {{ command: cmd }} }}
          ] }} }}
        }}, doc);
        const panel = doc.getElementById("claude-live-corr-clone");
        api.finalizeLiveClaudeTrace("corr-clone", doc, {{}});
        const clone = panel.cloneNode(true);
        const dead = stepRows(clone)[0];
        dead.click();
        const deadOpen = dead.classList.contains("is-open");
        api.bindLiveClaudeTracePanel(clone);
        const row = stepRows(clone)[0];
        row.click();
        return {{ deadOpen, liveOpen: row.classList.contains("is-open") }};
        """
    )
    assert out["deadOpen"] is False
    assert out["liveOpen"] is True


def _numbers(calls: str) -> dict:
    """Lines and notes of the card, top to bottom, after the given calls. say(n, extra) sends one text step."""
    return _node(
        """
        const say = (n, extra) => api.appendLiveClaudeStep("corr-n",
          { type: "assistant", raw: { type: "assistant", message: { content: [{ type: "text", text: "s" }] } } },
          doc, Object.assign({ step_index: n }, extra || {}));
        """
        + calls
        + """
        const panel = card || doc.getElementById("claude-live-corr-n");
        const host = panel.querySelector(".agent-live-trace__steps");
        return { rows: host.children.map((c) => c.className.includes("__note")
            ? c.textContent : c.querySelector(".agent-live-trace__step-line").textContent),
          titles: host.children.filter((c) => !c.className.includes("__note"))
            .map((c) => c.querySelector(".agent-live-trace__step-line").title),
          heading: panel.querySelector(".agent-live-trace__heading").textContent };
        """
    )


def test_the_row_number_is_the_stored_step_index_and_a_gap_is_named() -> None:
    out = _numbers("let card; say(0); say(1); say(5); say(7);")
    assert out["rows"] == ["#0 s", "#1 s", "Steps #2 to #4 are not in this card (3 steps).", "#5 s",
                           "Step #6 is not in this card.", "#7 s"]
    assert out["titles"][2] == "turn corr-n step 5"
    assert out["heading"].endswith("4 steps")


def test_a_page_loaded_mid_turn_says_what_it_does_not_hold() -> None:
    assert _numbers("let card; say(40);")["rows"] == ["Steps #0 to #39 are not in this card (40 steps).", "#40 s"]


def test_a_second_attempt_counts_from_zero_and_is_not_a_gap() -> None:
    out = _numbers("""let card; say(0, {attempt: 1, attempt_correlation_id: "a1"}); say(1, {attempt: 1, attempt_correlation_id: "a1"});
                      say(0, {attempt: 2, attempt_correlation_id: "a2"});""")
    assert out["rows"] == ["#0 s", "#1 s", "Attempt 2: steps count from #0 again.", "#0 s"]
    assert out["titles"][-1] == "turn a2 step 0"


def test_steps_lost_at_the_end_are_named_when_the_reply_lands() -> None:
    whole = _numbers('say(0); say(1); let card = api.finalizeLiveClaudeTrace("corr-n", doc, {}, {harness_step_count: 2});')
    short = _numbers('say(0); say(1); let card = api.finalizeLiveClaudeTrace("corr-n", doc, {}, {harness_step_count: 5});')
    assert whole["rows"] == ["#0 s", "#1 s"]
    assert short["rows"] == ["#0 s", "#1 s", "Steps #2 to #4 are not in this card (3 steps)."]
    assert short["heading"].endswith("2 steps")


def test_a_huge_step_body_is_cut_and_says_by_how_much() -> None:
    out = _node(
        """
        api.appendLiveClaudeStep("corr-big", { type: "user", raw: { type: "user", message: { content: [
          { type: "tool_result", tool_use_id: "t", content: "x".repeat(100007) } ] } } }, doc);
        const text = doc.getElementById("claude-live-corr-big").querySelector(".agent-live-trace__step-detail").textContent;
        return { length: text.length, end: text.slice(-12) };
        """
    )
    assert out["end"].endswith("x…(+7 chars)")
    assert out["length"] == 100000 + len("…(+7 chars)")


def test_a_reply_from_an_attempt_this_page_never_saw_says_so() -> None:
    out = _numbers("""say(0, {attempt: 1, attempt_correlation_id: "a1"});
        let card = api.finalizeLiveClaudeTrace("corr-n", doc, {}, {harness_step_count: 6, attempt: 2, attempt_correlation_id: "a2"});""")
    assert out["rows"] == ["#0 s", "Attempt 2: steps count from #0 again.",
                           "Steps #0 to #5 are not in this card (6 steps)."]


def test_a_rerun_of_the_same_attempt_that_lost_its_first_step_is_named() -> None:
    out = _numbers("let card; say(0); say(1); say(2); say(1);")
    assert out["rows"] == ["#0 s", "#1 s", "#2 s", "The turn ran again: steps count from #0 again.",
                           "Step #0 is not in this card.", "#1 s"]


def test_a_thinking_step_opens_to_the_thinking_not_the_word_assistant() -> None:
    thought = "The lease row is stale because " + "the renewal never ran. " * 12
    out = _node(
        f"""
        api.appendLiveClaudeStep("corr-think", {{ type: "assistant", raw: {{ type: "assistant", message: {{ content: [
          {{ type: "thinking", thinking: {json.dumps(thought)} }} ] }} }} }}, doc);
        const panel = doc.getElementById("claude-live-corr-think");
        return {{ line: panel.querySelector(".agent-live-trace__step-line").textContent,
          detail: panel.querySelector(".agent-live-trace__step-detail").textContent }};
        """
    )
    assert out["line"].startswith(f"#0 thinking ({len(thought)} chars): The lease row")
    assert out["detail"] == thought
