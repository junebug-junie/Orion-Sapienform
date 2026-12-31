(function (global) {
  // Saved pictures of people, inside the "People Orion knows" card (issue #5753).
  // Look at what is saved of a person (or of someone nobody named) and delete one
  // picture or all of it. Reads and deletes through /api/saved-pictures
  // (scripts/saved_pictures_routes.py). Deleting cannot be undone, so every delete
  // first shows a fresh count, and "deleted" is only shown when the server says the
  // files and the rows are gone.
  //
  // textContent only, never innerHTML: names come from the database.

  const THUMB_RE = /^thumb:([0-9a-f]{64})$/;
  const BASE = "/api/saved-pictures";
  const BTN = "text-[11px] rounded px-2 py-1 border border-gray-700 text-gray-300 hover:text-white";
  const RED = "text-[11px] rounded px-2 py-1 border border-red-700 text-red-300 hover:text-red-100";

  function el(doc, tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function button(doc, cls, text, action, onClick) {
    const b = el(doc, "button", cls, text);
    b.setAttribute("type", "button");
    b.setAttribute("data-saved-action", action);
    b.addEventListener("click", onClick);
    return b;
  }

  function n(count, one, many) { return count + " " + (count === 1 ? one : many); }

  function goes(c) {
    return n(Number(c.pictures || 0), "picture file", "picture files") + " and " +
      n(Number(c.face_vectors || 0), "face vector", "face vectors");
  }

  // Old crops that could be theirs or someone else's: never deleted, and never kept quiet about.
  function unsure(k) {
    if (!k) return "";
    return " " + n(k, "older picture", "older pictures") + " from the same moments " + (k === 1 ? "stays" : "stay") +
      ", because the camera reader cannot tell whose " + (k === 1 ? "it is." : "they are.");
  }

  function confirmText(what, c, scope) {
    if (scope === "crop") {
      return "Delete this picture? " + goes(c) + " will go, with the camera frames kept from that moment. This cannot be undone.";
    }
    return "Delete everything saved of " + what + "? " + goes(c) + " from " + n(Number(c.crops || 0), "sighting", "sightings") +
      " will go, with the camera frames kept from those moments. That includes pictures of anyone else that were sorted in with them. This cannot be undone." + unsure(Number(c.unmatched || 0));
  }

  // `shown`: the count from the confirm step. New pictures, or an older group just linked to them, can join in between.
  function doneText(r, shown) {
    let t = "Deleted: " + goes({ pictures: r.pictures_deleted, face_vectors: r.face_vectors_deleted }) + ".";
    if (r.pictures_kept_shared) t += " " + n(r.pictures_kept_shared, "file stays because", "files stay because") + " another saved picture uses it.";
    const extra = shown ? Number(r.crops_deleted || 0) - Number(shown.crops || 0) : 0;
    if (extra > 0) t += " That is " + n(extra, "more sighting", "more sightings") + " than the count you saw.";
    const m = /^older_pictures_not_matched:(\d+)$/.exec((r.warnings || [])[0] || "");
    return t + unsure(m ? Number(m[1]) : 0);
  }

  function errorText(error) {
    const e = String(error || "");
    if (e === "saved_pictures_delete_no_answer_yet") return "No answer yet, so I cannot say it is deleted. It may still finish. Open this again in a few minutes.";
    if (e === "saved_pictures_delete_not_running") return "Not deleted: the part that deletes pictures is not running.";
    if (e === "busy") return "Not deleted: the camera reader was busy. Please try again.";
    if (e === "not_found") return "There is nothing saved under this any more.";
    if (e.indexOf("picture_files_not_deleted") === 0 || e.indexOf("story_picture") === 0) return "Not finished: not every picture file could be removed, so the records are kept. Please try again. (" + e + ")";
    if (e.indexOf("rows_not_deleted") === 0) return "Not finished: the picture files are gone, but their records are not. Please try again. (" + e + ")";
    if (e.indexOf("failed:") === 0 || e === "saved_pictures_delete_reply_undecodable" || e.indexOf("status 5") === 0) {
      return "Something went wrong, so I cannot say it is deleted. Open this again to see what is left. (" + e + ")";
    }
    return "Not deleted. (" + (e || "unknown reason") + ")";
  }

  function when(iso) {
    const d = new Date(iso);
    return isNaN(d) ? "" : d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  }

  function thumb(doc, ref, alt) {
    const m = THUMB_RE.exec(String(ref || ""));
    if (!m) return el(doc, "div", "w-16 h-16 rounded bg-gray-900 text-[10px] text-gray-500 flex items-center justify-center", "no picture");
    const img = el(doc, "img", "w-16 h-16 rounded object-cover bg-gray-900");
    img.setAttribute("src", "/api/vision/crop-thumbs/" + m[1]);
    img.setAttribute("alt", alt);
    img.setAttribute("loading", "lazy");
    return img;
  }

  function after(next) {
    return next ? "&after_at=" + encodeURIComponent(next.at) + "&after_id=" + encodeURIComponent(next.id) : "";
  }

  async function getJson(fetchFn, url) {
    const resp = await fetchFn(url);
    const body = await resp.json();
    if (!resp.ok || !body || !body.ok) throw new Error("status " + resp.status);
    return body;
  }

  async function sendDelete(fetchFn, scope, id) {
    let resp;
    try {
      resp = await fetchFn(BASE + "/delete", { method: "POST",
        headers: { "Content-Type": "application/json", "X-Requested-With": "orion-hub" },
        body: JSON.stringify({ scope: scope, id: id }) });
    } catch (_e) {
      return { ok: false, error: "saved_pictures_delete_no_answer_yet" };    // sent, and the line dropped
    }
    const body = await resp.json().catch(function () { return {}; });
    if (resp.ok) return typeof body.ok === "boolean" ? body : { ok: false, error: "saved_pictures_delete_no_answer_yet" };
    if (resp.status === 504 && !body.detail) return { ok: false, error: "saved_pictures_delete_no_answer_yet" };
    return { ok: false, error: typeof body.detail === "string" ? body.detail : "status " + resp.status };
  }

  // A delete button that becomes a confirm step in place. done(result) runs only when ok.
  function deleter(doc, fetchFn, o) {
    const box = el(doc, "div", "space-y-1");
    function idle(note) {
      box.textContent = "";
      const b = button(doc, RED, o.text, "delete", ask);
      b.setAttribute("aria-label", o.label);
      box.appendChild(b);
      if (note) { const p = el(doc, "p", "text-[11px] text-amber-300", note); p.setAttribute("role", "status"); box.appendChild(p); }
    }
    async function ask() {
      box.textContent = "";
      box.appendChild(el(doc, "p", "text-[11px] text-gray-400", "Counting…"));
      let counts;
      try {
        counts = (await getJson(fetchFn, BASE + "/count?scope=" + o.scope + "&id=" + encodeURIComponent(o.id))).counts;
      } catch (_e) { idle("Could not count what is saved, so nothing was deleted."); return; }
      box.textContent = "";
      const q = el(doc, "p", "text-[11px] text-gray-100", confirmText(o.what, counts, o.scope));
      q.setAttribute("role", "alert");
      box.appendChild(q);
      const row = el(doc, "div", "flex gap-2");
      row.appendChild(button(doc, RED, "Delete for good", "confirm", function () { run(counts); }));
      const keep = button(doc, BTN, "Keep", "keep", function () { idle(); });
      row.appendChild(keep);
      box.appendChild(row);
      keep.focus();
    }
    async function run(counts) {
      box.textContent = "";
      const p = el(doc, "p", "text-[11px] text-gray-400", "Deleting… this can take a few minutes.");
      p.setAttribute("role", "status");
      p.setAttribute("data-saved-busy", "1");
      box.appendChild(p);
      const r = await sendDelete(fetchFn, o.scope, o.id);
      if (!r.ok) { idle(errorText(r.error)); return; }
      box.textContent = "";
      const d = el(doc, "p", "text-[11px] text-emerald-300", doneText(r, counts));
      d.setAttribute("role", "status");
      box.appendChild(d);
      if (o.done) o.done(r);
    }
    idle();
    return box;
  }

  // Everything saved of one person or one unnamed individual, as a list to pick from.
  function renderSaved(doc, fetchFn, target) {
    const root = el(doc, "div", "space-y-2 border-t border-gray-700 pt-2");
    root.setAttribute("data-saved-open", "1");
    const head = el(doc, "p", "text-[11px] text-gray-400", "Loading…");
    const grid = el(doc, "div", "flex flex-wrap gap-2");
    const more = el(doc, "div");
    root.appendChild(head); root.appendChild(grid); root.appendChild(more);

    function tile(c) {
      const t = el(doc, "div", "w-24 space-y-1");
      t.setAttribute("data-crop-id", c.crop_id);
      t.appendChild(thumb(doc, c.image_ref, "Saved picture from " + c.camera + ", " + when(c.at)));
      t.appendChild(el(doc, "div", "text-[10px] text-gray-500 break-words", c.camera + " · " + when(c.at) + (c.face_vector ? " · face" : "")));
      t.appendChild(deleter(doc, fetchFn, { scope: "crop", id: c.crop_id, what: "this picture", text: "Delete",
        label: "Delete the picture from " + c.camera + ", " + when(c.at), done: function () {
          const img = t.querySelector("img");
          if (img) img.remove();
        } }));
      return t;
    }

    async function load(next) {
      more.textContent = "";
      let body;
      try {
        body = await getJson(fetchFn, BASE + "?scope=" + target.scope + "&id=" + encodeURIComponent(target.id) + after(next));
      } catch (_e) {
        if (!next) { head.textContent = "Could not load the saved pictures."; return; }
        more.appendChild(button(doc, BTN, "Could not load more. Try again", "more", function () { load(next); }));
        return;
      }
      if (!next) {
        const c = body.counts;
        head.textContent = c.crops || c.pictures ? "Saved: " + goes(c) + "." : "Nothing is saved of " + target.what + "." + unsure(Number(c.unmatched || 0));
        if ((c.crops || c.pictures) && target.scope !== "unsorted") {
          const all = deleter(doc, fetchFn, { scope: target.scope, id: target.id, what: target.what,
            text: "Delete everything saved of " + target.what, label: "Delete everything saved of " + target.what,
            done: function () { grid.textContent = ""; more.textContent = ""; head.textContent = "Nothing is saved of " + target.what + "." + unsure(Number(c.unmatched || 0)); } });
          all.setAttribute("data-saved-all", "1");
          root.insertBefore(all, grid);
        }
        (body.belongings || []).forEach(function (b) {
          const line = el(doc, "div", "text-[11px] text-gray-400 space-y-1");
          line.appendChild(el(doc, "div", "", "Also saved, and not deleted with them: " + String(b.label || b.kind) + " (" + b.kind + ", " + b.camera + ")"));
          line.appendChild(deleter(doc, fetchFn, { scope: "individual", id: b.individual_id, what: String(b.label || b.kind),
            text: "Delete those", label: "Delete everything saved of " + String(b.label || b.kind) }));
          root.appendChild(line);
        });
      }
      body.crops.forEach(function (c) { grid.appendChild(tile(c)); });
      if (body.next) {
        more.appendChild(button(doc, BTN, "Show more", "more", function () { load(body.next); }));
      }
    }
    load(null);
    return root;
  }

  // A "Saved pictures" button that opens the list under itself.
  function toggle(doc, fetchFn, target) {
    const box = el(doc, "div", "space-y-2");
    let open = null;
    const b = button(doc, BTN, "Saved pictures", "toggle", function () {
      if (open) { open.remove(); open = null; } else { open = renderSaved(doc, fetchFn, target); box.appendChild(open); }
      b.setAttribute("aria-expanded", open ? "true" : "false");
    });
    b.setAttribute("aria-expanded", "false");
    b.setAttribute("aria-label", "Saved pictures of " + target.what);
    box.appendChild(b);
    return box;
  }

  // "People without a name": who the cameras saved and nobody named, one camera at a time.
  function mountUnnamed(doc, fetchFn) {
    const host = doc.getElementById("unnamedPeople");
    if (!host) return null;
    const list = el(doc, "div", "space-y-2");
    let open = false;
    const b = button(doc, BTN, "Pictures of people without a name", "unnamed", function () {
      open = !open;
      b.setAttribute("aria-expanded", open ? "true" : "false");
      list.textContent = "";
      if (open) load("", null);
    });
    b.setAttribute("aria-expanded", "false");
    host.appendChild(b);
    host.appendChild(list);

    async function load(camera, next) {
      let body;
      try {
        body = await getJson(fetchFn, BASE + "/unnamed?camera=" + encodeURIComponent(camera) + after(next));
      } catch (_e) {
        if (!next) { list.textContent = "Could not load them."; return; }
        const again = button(doc, BTN, "Could not load more. Try again", "more-unnamed", function () { again.remove(); load(camera, next); });
        list.appendChild(again);
        return;
      }
      if (!next) {
        list.textContent = "";
        const select = el(doc, "select", "bg-gray-900 text-gray-100 text-xs rounded px-1 py-1 border border-gray-700");
        select.setAttribute("aria-label", "Camera");
        [{ camera: "", people: body.cameras.reduce(function (s, c) { return s + c.people; }, 0) }].concat(body.cameras).forEach(function (c) {
          const opt = el(doc, "option", "", (c.camera || "Every camera") + " (" + c.people + ")");
          opt.setAttribute("value", c.camera);
          select.appendChild(opt);
        });
        select.value = camera;
        select.addEventListener("change", function () { load(select.value, null); });
        list.appendChild(select);
        body.cameras.forEach(function (c) {
          if (!c.unsorted || (camera && c.camera !== camera)) return;
          const line = el(doc, "div", "text-[11px] text-gray-400 space-y-1");
          line.setAttribute("data-unsorted", c.camera);
          line.appendChild(el(doc, "div", "", c.camera + ": " + n(c.unsorted, "older picture", "older pictures") + " of people, not sorted into anyone"));
          line.appendChild(toggle(doc, fetchFn, { scope: "unsorted", id: c.camera, what: "people not sorted into anyone" }));
          list.appendChild(line);
        });
        if (!body.people.length) list.appendChild(el(doc, "p", "text-[11px] text-gray-500", "Nobody without a name is saved."));
      }
      body.people.forEach(function (p) {
        const card = el(doc, "div", "rounded-lg border border-gray-700 bg-gray-800/60 p-2 space-y-2");
        card.setAttribute("data-individual-id", p.individual_id);
        const row = el(doc, "div", "flex items-center gap-3");
        row.appendChild(thumb(doc, p.image_ref, "Someone without a name, " + p.camera));
        row.appendChild(el(doc, "div", "text-[11px] text-gray-400", p.camera + " · last seen " + when(p.last_seen_at) + " · " + n(p.visits, "visit", "visits")));
        card.appendChild(row);
        card.appendChild(toggle(doc, fetchFn, { scope: "individual", id: p.individual_id, what: "this person" }));
        list.appendChild(card);
      });
      if (body.next) {
        const m = button(doc, BTN, "Show more", "more-unnamed", function () { m.remove(); load(camera, body.next); });
        list.appendChild(m);
      }
    }
    return { load: load };
  }

  const api = { goes: goes, confirmText: confirmText, doneText: doneText, errorText: errorText, toggle: toggle, mountUnnamed: mountUnnamed };
  global.OrionSavedPictures = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof document !== "undefined" && typeof global.fetch === "function") {
    const start = function () { mountUnnamed(document, global.fetch.bind(global)); };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
