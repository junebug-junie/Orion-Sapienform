(function () {
  "use strict";

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function renderStands(container, stands) {
    container.textContent = "";
    if (!stands || !stands.length) {
      container.appendChild(el("p", "meta", "No positions held yet."));
      return;
    }
    stands.forEach(function (s) {
      var cur = s.current || {};
      var card = el("div", "card");
      var head = el("div", "");
      head.appendChild(el("span", "badge " + (s.stage === "mine" ? "mine" : ""), s.stage || "trying"));
      head.appendChild(el("span", "badge", s.thread_id || ""));
      if (s.disputed_count > 0) {
        head.appendChild(el("span", "badge disputed", s.disputed_count + " disputed"));
      }
      card.appendChild(head);
      card.appendChild(el("p", "prose", "HOLD: " + (cur.holds || "")));
      if (cur.because) card.appendChild(el("p", "meta", "BECAUSE: " + cur.because));
      if (cur.so) card.appendChild(el("p", "meta", "SO: " + cur.so));
      if (cur.would_change_it) card.appendChild(el("p", "meta", "WOULD CHANGE IT: " + cur.would_change_it));
      if (s.history && s.history.length > 1) {
        var det = el("details", "");
        det.appendChild(el("summary", "", "History (" + s.history.length + " versions)"));
        s.history.forEach(function (v) {
          det.appendChild(el("p", "meta", "v" + v.version + " (" + v.move + ", " + String(v.created_at || "").slice(0, 10) + "): " + (v.holds || "") + (v.why_moved ? " — " + v.why_moved : "")));
        });
        card.appendChild(det);
      }
      if (s.meetings && s.meetings.length) {
        var mdet = el("details", "");
        mdet.appendChild(el("summary", "", "Meetings (" + s.meetings.length + ")"));
        s.meetings.forEach(function (m) {
          var line = (m.day || "") + " — Orion: " + m.orion_says + ", second reading: " + (m.second_reading || "pending") + (m.disputed ? " [DISPUTED]" : "");
          mdet.appendChild(el("p", "meta", line));
        });
        card.appendChild(mdet);
      }
      container.appendChild(card);
    });
  }

  function renderPages(container, pages) {
    container.textContent = "";
    if (!pages || !pages.length) {
      container.appendChild(el("p", "meta", "No pages written yet."));
      return;
    }
    pages.forEach(function (p) {
      var card = el("div", "card");
      var meta = String(p.created_at || "").slice(0, 10) + " · " + (p.thread_id || "") + (p.withdrawn_at ? " (taken back)" : "");
      card.appendChild(el("div", "meta", meta));
      card.appendChild(el("p", "prose", p.words || ""));
      container.appendChild(card);
    });
  }

  function renderSittings(container, sittings) {
    container.textContent = "";
    if (!sittings || !sittings.length) {
      container.appendChild(el("p", "meta", "No sittings yet."));
      return;
    }
    sittings.forEach(function (s) {
      var card = el("div", "card");
      var meta = (s.kind || "") + " · " + (s.thread_id || "none") + " · " + (s.outcome || "open") + " · " + String(s.queued_at || "").slice(0, 16);
      card.appendChild(el("div", "meta", meta));
      var btn = el("button", "", "Read full sitting");
      var body = el("div", "");
      btn.addEventListener("click", function () {
        btn.disabled = true;
        fetch("/api/wonder/sittings/" + encodeURIComponent(s.sitting_id))
          .then(function (r) { return r.json(); })
          .then(function (data) {
            body.textContent = "";
            (data.turns || []).forEach(function (t) {
              body.appendChild(el("h3", "", "Turn " + t.n));
              body.appendChild(el("p", "meta", "Shown:"));
              body.appendChild(el("p", "prose", t.shown || ""));
              body.appendChild(el("p", "meta", "Orion:"));
              body.appendChild(el("p", "prose", t.reply || ""));
            });
          })
          .catch(function (err) {
            body.appendChild(el("p", "error", "Could not load sitting: " + err));
            btn.disabled = false;
          });
      });
      card.appendChild(btn);
      card.appendChild(body);
      container.appendChild(card);
    });
  }

  function renderThreads(container, threads) {
    container.textContent = "";
    (threads || []).forEach(function (t) {
      var card = el("div", "card");
      card.appendChild(el("span", "badge", t.kind || ""));
      card.appendChild(el("span", "badge", t.status || ""));
      if (t.words_by === "juniper" || t.words_by === "orion") {
        card.appendChild(el("span", "badge", t.words_by === "juniper" ? "yours" : "Orion's"));
      }
      card.appendChild(el("span", "meta", t.thread_id || ""));
      card.appendChild(el("p", "prose", t.words || ""));
      container.appendChild(card);
    });
  }

  function load() {
    fetch("/api/wonder")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (data) {
        var line = data.line || {};
        document.getElementById("wonderLineState").textContent =
          "Line: " + (line.state || "off") + (line.at ? " (" + String(line.at).slice(0, 19) + ")" : "");
        renderStands(document.getElementById("wonderStands"), data.stands);
        renderPages(document.getElementById("wonderPages"), data.pages);
        renderSittings(document.getElementById("wonderSittings"), data.sittings);
        renderThreads(document.getElementById("wonderThreads"), data.threads);
      })
      .catch(function (err) {
        document.getElementById("wonderError").textContent = "Could not load wonder data: " + err;
      });
  }

  function ask(event) {
    event.preventDefault();
    var words = document.getElementById("wonderAskWords");
    var experiment = document.getElementById("wonderAskExperiment");
    var send = document.getElementById("wonderAskSend");
    var said = document.getElementById("wonderAskSaid");
    send.disabled = true;
    said.className = "meta";
    said.textContent = "Sending…";
    fetch("/api/wonder/threads", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ words: words.value, kind: experiment.checked ? "experiment" : "question" })
    })
      .then(function (r) {
        return r.json().then(function (data) {
          if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "HTTP " + r.status);
          return data;
        });
      })
      .then(function (data) {
        said.textContent = data.added
          ? "Kept. The next sitting that starts something new offers it first."
          : "That question was already there (" + data.thread_id + "). The next sitting that starts something new offers it first.";
        if (data.added) {
          words.value = "";
          experiment.checked = false;
        }
        load();
      })
      .catch(function (err) {
        said.className = "error";
        said.textContent = "Not kept: " + err.message;
      })
      .then(function () { send.disabled = false; });
  }

  if (typeof document !== "undefined") {
    document.getElementById("wonderAskForm").addEventListener("submit", ask);
    load();
  }
})();
