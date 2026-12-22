(function (global) {
  // Where the Hub chat thread sits when something new lands in it (issue #4953).
  //
  // The rule: if she was at the bottom, stay at the bottom. If she scrolled up to
  // read, do not move her. "Was" means before the change: measured after it, a
  // tall message always reads as scrolled up. So every writer does
  //
  //   const place = OrionChatScroll.before(thread);
  //   ...change the thread...
  //   place.settle();
  //
  // Used by app.js, consult.js, session-threads.js and agent-claude-trace.js.

  const NEAR_PX = 40;
  const states = new WeakMap();   // element -> {following, top, clicked}

  function shown(el) { return el.clientHeight > 0; }

  function atBottom(el) {
    return el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR_PX;
  }

  function pin(el, st) {
    el.scrollTop = el.scrollHeight;
    st.top = el.scrollTop;
    st.following = true;
  }

  // One reading of where she is, for a scroll, a click, a loaded picture and every writer.
  // Off the bottom is not enough to say she left it: a picture still downloading already
  // has its height, and a scroll event after growth finds her above the new bottom. She
  // left it if she moved up, or if her click opened text, which she reads from its top.
  // st.clicked is the thread's height when she clicked, 0 when no click is in progress.
  function look(el, st) {
    if (!shown(el)) return;
    if (atBottom(el)) st.following = true;
    else if (el.scrollTop < st.top || (st.clicked && el.scrollHeight > st.clicked)) st.following = false;
    st.top = el.scrollTop;
  }

  // following answers "was she at the bottom?" where measuring now is too late or
  // not possible: another Hub tab hides the thread, a picture has loaded and already
  // grown, or the thread changed size.
  function watch(el) {
    let st = states.get(el);
    if (st) return st;
    st = { following: !shown(el) || atBottom(el), top: el.scrollTop || 0, clicked: 0 };
    states.set(el, st);
    if (typeof el.addEventListener === "function") {
      el.addEventListener("scroll", function () { look(el, st); });
      // A click can open or close text, which moves the bottom without a scroll. Look once
      // the click has done its work; capture, so no button can swallow it. Opening can also
      // show a scrollbar and so resize the thread first, and the observer below must not
      // pin her then.
      el.addEventListener("click", function () {
        st.clicked = el.scrollHeight;
        global.setTimeout(function () { look(el, st); st.clicked = 0; }, 0);
      }, true);
      // load does not bubble, so this listens on the way down.
      el.addEventListener("load", function () {
        look(el, st);
        if (st.following && shown(el)) pin(el, st);
      }, true);
    }
    if (typeof global.ResizeObserver === "function") {
      new global.ResizeObserver(function () {
        // Back from another tab, the composer took height, or a new width rewrapped the text.
        if (st.following && !st.clicked && shown(el)) pin(el, st);
      }).observe(el);
    }
    return st;
  }

  // Is she at the bottom now? For text that arrives after a click opened it: she is
  // reading from its top, so it must not count as "at the bottom" from before.
  function measure(el) {
    const st = watch(el);
    if (shown(el)) st.following = atBottom(el);
    return st;
  }

  // A hidden thread cannot be measured, so there every row counts as in view.
  function inView(el, row) {
    if (row.parentNode !== el) return false;
    if (!shown(el)) return true;
    const c = el.getBoundingClientRect();
    const r = row.getBoundingClientRect();
    return r.bottom > c.top && r.top < c.bottom;
  }

  // force: go to the bottom wherever she was. Only for her own message.
  function before(el, opts) {
    const st = watch(el);
    look(el, st);   // her last scroll or click may not have been looked at yet
    const follow = !!(opts && opts.force) || st.following;
    // A row she has on screen while scrolled up: moving or removing it takes its text away.
    function reading(row) { return !follow && inView(el, row); }
    return {
      reading: reading,
      // Put a row at the end of the thread, where new things are, unless she is reading it.
      toEnd: function (row) { if (!reading(row)) el.appendChild(row); },
      settle: function () {
        if (!follow) return;
        if (shown(el)) pin(el, st);
        else st.following = true;   // pinned when the thread is shown again
      },
    };
  }

  global.OrionChatScroll = { before: before, measure: measure };
})(typeof window !== "undefined" ? window : globalThis);
