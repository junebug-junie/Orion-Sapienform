(function () {
  // Host-reach census tab: iframe at /host-reach (host_reach_census_routes.py).
  // Same show/hide + hash lifecycle pattern as gpu_pool_tab.js.
  const PANEL_HASH = "#host-reach";

  document.addEventListener("DOMContentLoaded", () => {
    const panel = document.getElementById("host-reach");
    const tabButton = document.getElementById("hostReachTabButton");
    const panelFrame = document.getElementById("hostReachPanelFrame");
    const panelRefresh = document.getElementById("hostReachPanelRefresh");

    if (!panel || !tabButton) {
      return;
    }

    function styleTabButton(button, isActive) {
      if (!button) return;
      button.classList.toggle("bg-indigo-600", isActive);
      button.classList.toggle("text-white", isActive);
      button.classList.toggle("border-indigo-500", isActive);
      button.classList.toggle("bg-gray-800", !isActive);
      button.classList.toggle("text-gray-200", !isActive);
      button.classList.toggle("border-gray-700", !isActive);
    }

    function activatePanel() {
      document.querySelectorAll("#appPanels section[data-panel]").forEach((section) => {
        const key = section.getAttribute("data-panel");
        section.classList.toggle("hidden", key !== "host-reach");
      });
      document.querySelectorAll("a[data-hash-target]").forEach((anchor) => {
        styleTabButton(anchor, anchor === tabButton);
      });
      history.replaceState(null, "", PANEL_HASH);
    }

    function deactivatePanel() {
      panel.classList.add("hidden");
      styleTabButton(tabButton, false);
    }

    tabButton.addEventListener("click", (event) => {
      event.preventDefault();
      activatePanel();
    });

    document.querySelectorAll("a[data-hash-target]").forEach((anchor) => {
      if (anchor === tabButton) return;
      anchor.addEventListener("click", () => {
        deactivatePanel();
      });
    });

    window.addEventListener("hashchange", () => {
      setTimeout(() => {
        if (window.location.hash === PANEL_HASH) {
          activatePanel();
        } else if (!panel.classList.contains("hidden")) {
          deactivatePanel();
        }
      }, 0);
    });

    if (window.location.hash === PANEL_HASH) {
      setTimeout(() => activatePanel(), 0);
    }

    if (panelRefresh && panelFrame) {
      panelRefresh.addEventListener("click", () => {
        panelFrame.contentWindow?.location.reload();
      });
    }
  });
})();
