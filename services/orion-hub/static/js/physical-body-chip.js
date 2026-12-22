// Body presence chip: the Hermes car's state as the Hub last heard it.
// Reads GET /api/physical-body/state (scripts/physical_body_presence.py).
// "never published" and "stale" are shown as such, never as idle/calm.
(function () {
  "use strict";

  const URL = "/api/physical-body/state";
  // Latest orion-body frame pointer Hub has seen (body car Phase 3 §3.1).
  const CAMERA_URL = "/api/vision/frames/latest?stream_id=orion-body";
  const POLL_MS = 5000;
  const COLORS = {
    live: "border-emerald-600/50 bg-emerald-700/20 text-emerald-200",
    stale: "border-amber-600/50 bg-amber-700/20 text-amber-200",
    unreachable: "border-rose-600/50 bg-rose-700/20 text-rose-200",
    never_published: "border-gray-600 bg-gray-700/40 text-gray-300",
  };

  function leaf(state, name) {
    const l = state && state[name];
    return name + "=" + (l && l.availability ? l.availability : "unknown");
  }

  function fmtAge(v) {
    return v == null ? "?" : Math.round(v) + "s";
  }

  function chipText(data) {
    const status = (data && data.status) || "unknown";
    if (status === "never_published") return "Body: never published";
    const age = data.age_s == null ? "?" : Math.round(data.age_s) + "s";
    const s = data.state || {};
    const sess = sessionText(data);
    return "Body: " + status + " " + age + " · " + (s.control_mode || "?") + "/" + (s.command_owner || "?") + undrivable(s) + (sess ? " · " + sess : "");
  }

  // Phase 6: the session lease Juniper arms at the car (state.orion_session).
  // Orion may ask for a move only while it is live. Status and counts only:
  // a move's "why" is never shown on the chip. When the body state is not
  // live, the last session word may be old, so it is not shown as live.
  function sessionText(data) {
    const o = data && data.state && data.state.orion_session;
    if (!o || !o.status) return "";
    if (o.status === "ended") return "session ended: " + (o.ended_reason || "unknown");
    if (data.status !== "live") return "session unknown (body " + (data.status || "unknown") + ")";
    if (o.status === "pending_rc_proof") return "session waiting for RC proof";
    if (o.status === "live") {
      const left = Math.max(0, (Number(o.moves_max) || 0) - (Number(o.moves_used) || 0));
      return "session live, " + left + (left === 1 ? " move left" : " moves left");
    }
    return "session " + o.status;
  }

  function sessionLine(data) {
    const o = data && data.state && data.state.orion_session;
    if (!o || !o.status) return "session: none armed";
    const parts = ["session: " + (sessionText(data).replace(/^session /, "") || o.status)];
    parts.push((Number(o.moves_used) || 0) + " of " + (Number(o.moves_max) || 0) + " moves used");
    if (o.who) parts.push("armed by " + o.who);
    if (o.status !== "ended" && o.expires_at) parts.push("expires " + o.expires_at);
    return parts.join(", ");
  }

  // Live but cannot drive: the serial link is not ready or speaks the old
  // protocol. Shown in the chip text, not only the tooltip (issue #4713).
  function undrivable(s) {
    const v = (s && s.serial && s.serial.value) || null;
    if (!v) return "";
    if (v.proto != null && v.proto !== 2) return " · undrivable (proto " + v.proto + ")";
    if (v.ready === false) return " · undrivable (link not ready)";
    return "";
  }

  // Camera line from GET /api/vision/frames/latest?stream_id=orion-body.
  // Age is Hub's clock since it saw the pointer. Frames come only around a
  // drive or a body.inspect look, so "stale" at idle is normal, not broken.
  function cameraLine(frame) {
    if (!frame) return "camera: unknown (frame read failed)";
    if (frame.available === false) return "camera: no frame (" + (frame.reason || "unknown") + ")";
    const state = frame.stale ? "stale" : "live";
    return "camera: " + state + " (" + fmtAge(frame.age_sec) + ")";
  }

  function chipTitle(data, frame) {
    const s = (data && data.state) || {};
    const lines = [
      "status: " + ((data && data.status) || "unknown"),
      "age by hub clock " + fmtAge(data && data.received_age_s) + ", by Pi clock " + fmtAge(data && data.observed_age_s),
      ["uno", "serial", "e_stop", "battery"].map(function (n) { return leaf(s, n); }).join(" "),
    ];
    const last = data && data.outcomes && data.outcomes[0];
    lines.push(last ? "last outcome: " + last.status + " (" + last.reason + ")" : "last outcome: none");
    lines.push(sessionLine(data));
    if (frame !== undefined) lines.push(cameraLine(frame));
    lines.push("received " + ((data && data.received_count) || 0) + ", invalid " + ((data && data.invalid_count) || 0));
    return lines.join("\n");
  }

  async function refresh() {
    const chip = document.getElementById("physicalBodyChip");
    if (!chip) return;
    let data;
    try {
      const resp = await fetch(URL);
      data = await resp.json();
    } catch (err) {
      chip.textContent = "Body: hub read failed";
      chip.title = String(err && err.message ? err.message : err);
      return;
    }
    let frame = null;
    try {
      const fresp = await fetch(CAMERA_URL);
      frame = await fresp.json();
    } catch (err) {
      frame = null;
    }
    const color = COLORS[data.status] || COLORS.never_published;
    chip.className = "rounded-full border px-2 py-0.5 text-[10px] " + color;
    chip.textContent = chipText(data);
    chip.title = chipTitle(data, frame);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { chipText: chipText, chipTitle: chipTitle, cameraLine: cameraLine, sessionText: sessionText };
    return;
  }
  document.addEventListener("DOMContentLoaded", function () {
    refresh();
    setInterval(refresh, POLL_MS);
  });
})();
