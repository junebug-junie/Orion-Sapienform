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
  const states = new WeakMap();   // element -> {following, owed, top, height}

  function shown(el) { return el.clientHeight > 0; }

  function atBottom(el, height) {
    return el.scrollHeight - el.scrollTop - (height || el.clientHeight) <= NEAR_PX;
  }

  function pin(el, st) {
    el.scrollTop = el.scrollHeight;
    st.top = el.scrollTop;
    st.following = true;
    st.owed = false;
  }

  // following is only used where the thread cannot be measured: while another Hub
  // tab hides it, and when a picture finishes loading and has already grown.
  function watch(el) {
    let st = states.get(el);
    if (st) return st;
    st = { following: true, owed: false, top: el.scrollTop || 0, height: el.clientHeight || 0 };
    states.set(el, st);
    if (typeof el.addEventListener === "function") {
      el.addEventListener("scroll", function () {
        if (!shown(el)) return;
        // Growth below never lowers scrollTop, so only a move up means she left the bottom.
        if (atBottom(el)) st.following = true;
        else if (el.scrollTop < st.top) st.following = false;
        st.top = el.scrollTop;
      });
      // load does not bubble, so this listens on the way down.
      el.addEventListener("load", function () { if (st.following && shown(el)) pin(el, st); }, true);
    }
    if (typeof global.ResizeObserver === "function") {
      new global.ResizeObserver(function () {
        if (!shown(el)) return;
        // Back from another tab with news below, or the composer grew and took height.
        if (st.owed || (st.height && atBottom(el, st.height))) pin(el, st);
        st.height = el.clientHeight;
      }).observe(el);
    }
    return st;
  }

  function inView(el, row) {
    if (row.parentNode !== el || !shown(el)) return false;
    const c = el.getBoundingClientRect();
    const r = row.getBoundingClientRect();
    return r.bottom > c.top && r.top < c.bottom;
  }

  // force: go to the bottom wherever she was. Only for her own message.
  function before(el, opts) {
    const st = watch(el);
    const follow = !!(opts && opts.force) || (shown(el) ? atBottom(el) : st.following);
    return {
      // Put a row at the end of the thread, where new things are. A row she has on
      // screen while scrolled up stays where it is, or its text would leave her view.
      toEnd: function (row) {
        if (!follow && inView(el, row)) return;
        el.appendChild(row);
      },
      settle: function () {
        if (!follow) return;
        if (shown(el)) pin(el, st);
        else { st.following = true; st.owed = true; }
      },
    };
  }

  global.OrionChatScroll = { before: before };
})(typeof window !== "undefined" ? window : globalThis);
