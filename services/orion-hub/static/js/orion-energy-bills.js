// "Power bills" on the Orion Energy tab: which bills are on file, which are missing, and adding one.
// A PDF only fills in the form. Nothing is saved until Save, and the server checks it again.
(function () {
  "use strict";

  var FIELDS = [
    { name: "billing_period_start", label: "Service from", type: "date", required: true },
    { name: "billing_period_end", label: "Service to", type: "date", required: true },
    { name: "kwh_billed", label: "kWh billed", type: "number", required: true },
    { name: "current_charges", label: "New charges, total ($)", type: "number", required: true },
    { name: "taxes", label: "Taxes ($)", type: "number" },
    { name: "energy_charge", label: "Energy charges, all blocks ($)", type: "number" },
    { name: "customer_charge", label: "Customer charge ($)", type: "number" },
    { name: "adjustments", label: "Adjustments, all added up ($)", type: "number" },
    { name: "fees", label: "Lifeline and late fees ($)", type: "number" },
    { name: "credits", label: "Credits, as a minus ($)", type: "number" },
    { name: "amount_due", label: "Amount due ($)", type: "number" },
    { name: "due_date", label: "Due date", type: "date" },
  ];
  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  // orion-energy looks in its folder once a minute, then sql-writer stores the row.
  var WAIT_MS = 180000, POLL_MS = 5000;

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  // Bill dates are plain calendar days: never through Date(), which would shift them by time zone.
  function fmtDay(iso) {
    var p = String(iso).split("-");
    return MONTHS[+p[1] - 1] + " " + +p[2] + ", " + p[0];
  }

  function missingText(missing) {
    if (!missing || !missing.length) return "";
    return missing.map(function (m) {
      return "No bill on file for " + fmtDay(m.start) + " to " + fmtDay(m.end) +
        " (about " + m.bills + (m.bills === 1 ? " bill)." : " bills).");
    }).join(" ");
  }

  // Blank stays out of the payload: a line the bill does not show is unknown, not $0.
  function payloadFrom(values) {
    var out = {};
    FIELDS.forEach(function (f) {
      var raw = String(values[f.name] === undefined || values[f.name] === null ? "" : values[f.name]).trim();
      if (raw === "") return;
      out[f.name] = f.type === "number" ? Number(raw) : raw;
    });
    return out;
  }

  function missingRequired(payload) {
    return FIELDS.filter(function (f) { return f.required && payload[f.name] === undefined; })
      .map(function (f) { return f.label; });
  }

  function errorText(body) {
    var d = body && body.detail;
    if (typeof d === "string") return d;
    if (d && typeof d.message === "string") return d.message;
    if (Array.isArray(d) && d.length) {
      return d.map(function (e) {
        var name = e.loc && e.loc[e.loc.length - 1];
        var f = FIELDS.filter(function (x) { return x.name === name; })[0];
        return (f ? f.label : name) + ": " + e.msg;
      }).join("; ");
    }
    return "Hub did not answer. Nothing was saved.";
  }

  function landed(bills, payload, submittedAt) {
    return (bills || []).some(function (b) {
      return b.billing_period_start === payload.billing_period_start &&
        b.billing_period_end === payload.billing_period_end &&
        Date.parse(b.retrieved_at) >= Date.parse(submittedAt);
    });
  }

  function listHtml(bills) {
    if (!bills.length) return '<p class="text-gray-400">No bills on file yet.</p>';
    return '<table class="text-left"><thead class="text-gray-500"><tr><th class="pr-6 font-normal">Service dates</th>' +
      '<th class="pr-6 font-normal text-right">kWh</th><th class="font-normal text-right">Total</th></tr></thead><tbody>' +
      bills.map(function (b) {
        return '<tr><td class="pr-6">' + esc(fmtDay(b.billing_period_start) + " to " + fmtDay(b.billing_period_end)) +
          '</td><td class="pr-6 text-right font-mono">' + esc(Number(b.kwh_billed).toLocaleString("en-US")) +
          '</td><td class="text-right font-mono">$' + esc(Number(b.current_charges).toFixed(2)) + "</td></tr>";
      }).join("") + "</tbody></table>";
  }

  function init(doc) {
    var el = function (id) { return doc.getElementById(id); };
    var form = el("oeBillForm"), msg = el("oeBillMsg"), save = el("oeBillSave"), pdf = el("oeBillPdf");
    var CONFIRM = { replace: "Replace the bill on file", confirm_dates: "Dates are right, save it" };
    var confirmed = {};

    el("oeBillFields").innerHTML = FIELDS.map(function (f) {
      return '<label class="block text-[11px] text-gray-400">' + esc(f.label) + (f.required ? " (needed)" : "") +
        '<input name="' + f.name + '" type="' + f.type + '"' + (f.type === "number" ? ' step="any"' : "") +
        ' class="mt-1 w-full rounded border border-gray-700 bg-gray-900 px-2 py-1 text-sm text-gray-100" /></label>';
    }).join("");

    function say(text, tone) {
      msg.textContent = text;
      msg.className = "text-xs mt-2 " + (tone === "bad" ? "text-red-400" : tone === "good" ? "text-emerald-400" : "text-gray-300");
    }

    function clearConfirmed() {
      confirmed = {};
      save.textContent = "Save bill";
    }

    // Its own line, and it names the bill: the next bill's form may already be open by then.
    function sayWait(payload, text, tone) {
      var line = el("oeBillWait");
      line.textContent = "Bill for " + fmtDay(payload.billing_period_start) + " to " + fmtDay(payload.billing_period_end) + ": " + text;
      line.className = "text-xs mt-2 " + (tone === "bad" ? "text-red-400" : tone === "good" ? "text-emerald-400" : "text-gray-300");
    }

    function openForm(fields) {
      FIELDS.forEach(function (f) {
        var v = fields[f.name];
        form.elements[f.name].value = v === undefined || v === null ? "" : v;
      });
      clearConfirmed();
      form.classList.remove("hidden");
    }

    function refresh() {
      return fetch("/api/energy/bills").then(function (r) { return r.json(); }).catch(function () { return { ok: false }; })
        .then(function (data) {
          if (!data.ok) {
            el("oeBillMissing").textContent = "";
            el("oeBillList").textContent = "The bills on file can't be read right now.";
            return null;
          }
          el("oeBillMissing").textContent = missingText(data.missing);
          el("oeBillList").innerHTML = listHtml(data.bills);
          return data.bills;
        });
    }

    function waitFor(payload, submittedAt, deadline) {
      return refresh().then(function (bills) {
        if (landed(bills, payload, submittedAt)) { sayWait(payload, "saved and on file.", "good"); return; }
        if (Date.now() > deadline) {
          sayWait(payload, "handed over, but not on file after 3 minutes. Check the orion-energy log.", "bad");
          return;
        }
        setTimeout(function () { waitFor(payload, submittedAt, deadline); }, POLL_MS);
      });
    }

    el("oeBillUpload").onclick = function () { pdf.click(); };
    el("oeBillType").onclick = function () { openForm({}); say("Copy the numbers from the bill. Leave blank what it doesn't show."); };
    el("oeBillCancel").onclick = function () { form.classList.add("hidden"); say(""); };
    form.oninput = clearConfirmed;

    pdf.onchange = function () {
      var file = pdf.files && pdf.files[0];
      pdf.value = ""; // choosing the same file again must fire change
      if (!file) return;
      say("Reading the bill…");
      var body = new FormData();
      body.append("file", file);
      fetch("/api/energy/bills/read", { method: "POST", body: body })
        .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, body: j }; }); })
        .catch(function () { return { ok: false, body: { detail: "The PDF could not be sent to Hub." } }; })
        .then(function (res) {
          if (!res.ok) { openForm({}); say(errorText(res.body), "bad"); return; }
          openForm(res.body.fields);
          var blanks = FIELDS.filter(function (f) { return res.body.missing.indexOf(f.name) >= 0; }).map(function (f) { return f.label; });
          say(["Not saved yet. Check these against the bill, then save."]
            .concat(blanks.length ? ["Not found: " + blanks.join(", ") + "."] : [], res.body.notes).join(" "));
        });
    };

    form.onsubmit = function (ev) {
      ev.preventDefault();
      var values = {};
      FIELDS.forEach(function (f) { values[f.name] = form.elements[f.name].value; });
      var payload = payloadFrom(values);
      var need = missingRequired(payload);
      if (need.length) { say("Still needed: " + need.join(", ") + ".", "bad"); return; }
      save.disabled = true;
      say("Saving…");
      fetch("/api/energy/bills", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign({}, confirmed, payload)),
      })
        .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, body: j }; }); })
        .catch(function () { return { ok: false, body: null }; })
        .then(function (res) {
          save.disabled = false;
          if (!res.ok) {
            var code = res.body && res.body.detail && res.body.detail.code;
            if (CONFIRM[code]) { confirmed[code] = true; save.textContent = CONFIRM[code]; }
            say(errorText(res.body), "bad");
            return;
          }
          form.classList.add("hidden");
          say("");
          sayWait(payload, "handed over. It shows up below within about a minute…");
          return waitFor(payload, res.body.submitted_at, Date.now() + WAIT_MS);
        });
    };

    return refresh();
  }

  var api = { FIELDS: FIELDS, fmtDay: fmtDay, missingText: missingText, payloadFrom: payloadFrom,
    missingRequired: missingRequired, errorText: errorText, landed: landed, listHtml: listHtml, init: init };
  if (typeof window !== "undefined") window.OrionEnergyBills = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
