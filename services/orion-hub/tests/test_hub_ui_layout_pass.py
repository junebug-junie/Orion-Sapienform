"""Structural guards for the Hub chat-column layout pass.

Every assertion here is mutation-tested: reverting the change it names makes it
fail. An earlier version of this file passed a check that the new HTML and the
new function names EXIST, which stayed green when the Expand button, both
Dismiss-all handlers, and the wrapping fix itself were deleted. Existence is not
wiring -- assert the call site, not the definition.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
INDEX = REPO_ROOT / "services" / "orion-hub" / "templates" / "index.html"
APP_JS = REPO_ROOT / "services" / "orion-hub" / "static" / "js" / "app.js"


def _html() -> str:
    return INDEX.read_text(encoding="utf-8")


def _js() -> str:
    return APP_JS.read_text(encoding="utf-8")


def _slice(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    return text[start : text.index(end_marker, start)]


def _opening_tag(html: str, element_id: str) -> str:
    """The full opening tag carrying this id, so class assertions cannot drift
    onto a nested element's classes."""
    at = html.index(f'id="{element_id}"')
    return html[html.rindex("<", 0, at) : html.index(">", at) + 1]


def _classes(html: str, element_id: str) -> set[str]:
    """Class TOKENS on that element. Substring checks are not safe here: the
    modal roots carry aria-hidden="true", so `"hidden" in tag` passes even with
    the hidden class stripped -- which is exactly how this suite once let that
    mutation through."""
    tag = _opening_tag(html, element_id)
    match = re.search(r'\sclass="([^"]*)"', tag)
    return set(match.group(1).split()) if match else set()


# --- Skill Runner + Container bring-up collapse to one bar ------------------


def test_operator_tools_bar_replaces_the_two_stacked_panels() -> None:
    html = _html()
    assert 'id="operatorToolsBar"' in html
    assert 'id="operatorToolsOpenBtn"' in html


def test_both_operator_panels_live_inside_the_operator_tools_modal() -> None:
    """The point of the pass: they cost one bar of height, not two panels."""
    html = _html()
    modal = _slice(html, 'id="operatorToolsModalRoot"', 'id="chatMessageExpandModalRoot"')
    assert 'id="skillRunnerPanel"' in modal
    assert 'id="containerBringupPanel"' in modal
    # ...and nowhere else, or the height would be back.
    assert html.count('id="skillRunnerPanel"') == 1
    assert html.count('id="containerBringupPanel"') == 1


def test_operator_tools_button_is_wired_to_the_opener() -> None:
    js = _js()
    assert "operatorToolsOpenBtn.addEventListener('click', () => openOperatorToolsModal())" in js
    assert "operatorToolsModalClose.addEventListener" in js
    assert "isModalVisible(operatorToolsModalRoot)" in js


def test_new_modals_start_hidden() -> None:
    """Without `hidden` on the root these render over the whole page on load --
    the one regression here that would make the Hub unusable."""
    html = _html()
    for modal_id in ("operatorToolsModalRoot", "chatMessageExpandModalRoot"):
        assert "hidden" in _classes(html, modal_id), modal_id


# --- Voice card moves into the chat column ---------------------------------


def test_voice_visualizer_sits_between_the_chat_rule_and_the_transcript() -> None:
    html = _html()
    rule = html.index("Oríon + Juniper")
    visualizer = html.index('id="visualizerContainer"')
    transcript = html.index('id="conversation"')
    assert rule < visualizer < transcript, "voice card is not in the chat column"


def test_voice_card_is_height_constrained_and_cannot_grow_the_column() -> None:
    # The container's OWN tag -- scanning a window past it would pass on the
    # canvas's classes instead.
    classes = _classes(_html(), "visualizerContainer")
    assert "h-28" in classes
    assert "shrink-0" in classes
    assert "min-h-0" in classes


def test_canvas_is_sized_from_its_own_box_not_the_padded_container() -> None:
    """Measuring the container counted padding + the label row, so the bars
    drew past the bottom of the card."""
    js = _js()
    assert "visualizerCanvas.clientWidth" in js
    assert "visualizerCanvas.clientHeight" in js
    # Both dimensions, not just height: the container is gone from app.js
    # entirely now, so neither can quietly come back.
    assert "visualizerContainer" not in js
    assert "new ResizeObserver(setAllCanvasSizes)" in js


# --- Per-message expand ----------------------------------------------------


def test_messages_can_be_opened_full_screen() -> None:
    html = _html()
    assert 'id="chatMessageExpandModalRoot"' in html
    assert 'id="chatMessageExpandModalBody"' in html


def test_append_message_actually_builds_and_wires_the_expand_button() -> None:
    """Asserting only that openChatMessageExpandModal is DEFINED stayed green
    with the whole Expand block deleted."""
    js = _js()
    body = _slice(js, "function appendMessage(", "function collectConversationTurnsUpTo")
    assert "openChatMessageExpandModal(sender, [attachmentStrip, body, expandedPicture], displayText)" in body
    assert "expandBtn.addEventListener('click'" in body


def test_expand_button_is_gated_on_trimmed_text() -> None:
    """A whitespace-only turn is also a workflowOnlyTurn, so its body node is
    never appended -- an ungated button opens a blank full-screen modal."""
    js = _js()
    body = _slice(js, "function appendMessage(", "function collectConversationTurnsUpTo")
    assert "if (displayText.trim()) {" in body


def test_expand_modal_clones_and_refuses_to_open_on_nothing() -> None:
    js = _js()
    body = _slice(js, "function openChatMessageExpandModal", "function closeChatMessageExpandModal")
    assert "cloneNode(true)" in body
    assert "if (!nodes.length) return;" in body
    assert "built.map((n) => n.textContent" in body


# --- Elapsed turn timer ----------------------------------------------------


def test_each_turn_carries_its_own_clock() -> None:
    # On the turn itself (a chip in her message's header), not in the card header.
    # What it shows while turns run and end is checked in evals/turn_lanes_browser.py.
    assert 'id="chatTurnTimer"' not in _html()
    js = _js()
    assert "chip.dataset.turnClock = '1'" in js
    assert "headerEl.insertBefore(controls" in js


def test_a_turn_ends_on_its_own_closing_frame_not_on_an_idle_frame() -> None:
    """{"state": "idle"} does not say which turn it belongs to. With a chat and a
    deep turn running, ending on it would stop the clock of the one still working."""
    js = _js()
    body = _slice(js, "function updateStatusBasedOnState(", "function updateRoutingDebugPanel(")
    assert "finishTurn" not in body
    closed = _slice(js, "d.kind === 'turn_closed'", "d.kind === 'notification'")
    assert "clientTurnId: d.client_turn_id" in closed


def test_an_older_hub_still_ends_a_turn_on_its_idle_frame() -> None:
    """The page is served from the checkout, so after a pull it can be newer than the running Hub. A Hub
    from before turn_closed never sends that frame, and every message would keep its running clock.
    Behaviour in a real browser: evals/turn_lanes_browser.py, part 9."""
    js = _js()
    ready = _slice(js, "d.type === 'connection_ready'", "d.kind === 'consult_turn'")
    assert "hubSendsTurnClosed = d.turn_closed_frames === true" in ready
    idle = _slice(js, "if (d.state) { orionState = d.state;", "handleTtsFields(d);")
    assert "d.state === 'idle' && !hubSendsTurnClosed" in idle
    assert "turnTracker.running('ws').forEach((turn) => finishTurn(turn))" in idle


def test_each_transport_owns_the_clock_it_started() -> None:
    """A WebSocket reconnect landing mid-HTTP-turn must not stop that turn's
    timer, nor report the reconnect gap as the turn's duration."""
    js = _js()
    tracker = (APP_JS.parent / "turn-tracker.js").read_text(encoding="utf-8")
    assert "running('ws')" in _slice(tracker, "function disconnect(", "function reconnecting(")
    assert "turnTracker.disconnect(" in _slice(js, "function holdSocketTurns(", "function resumeTurns(")
    assert "const httpTurn = startTurn('http', messageNode);" in js
    assert ".finally(() => { finishTurn(httpTurn); });" in js


def test_socket_close_freezes_the_clock_instead_of_reconnect_repainting_it() -> None:
    js = _js()
    assert "holdSocketTurns();" in _slice(js, "socket.onclose = (e) => {", "socket.onerror")
    assert "repaint: false" in _slice(js, "function loseTurns(", "function holdSocketTurns(")
    assert "filter((turn) => !turn.reconnecting).forEach(paintTurnClock)" in _slice(js, "function startTurn(", "function attachTurnMessage(")


def test_the_timer_chip_cannot_throw_out_of_the_websocket_frame_handler() -> None:
    """paintTurnClock is reached from socket.onmessage's try/catch -- an unguarded
    module call there would abandon the rest of the frame."""
    js = _js()
    body = _slice(js, "function paintTurnClock(", "function syncTurnControls(")
    assert "window.OrionTurnTimer && window.OrionTurnTimer.formatTurnElapsed" in body
    assert "typeof format !== 'function'" in body


# --- Dismiss all -----------------------------------------------------------


def test_dismiss_all_buttons_exist_and_are_wired_to_their_handlers() -> None:
    html = _html()
    assert 'id="attentionDismissAllBtn"' in html
    assert 'id="notificationsDismissAllBtn"' in html
    js = _js()
    # The click wiring, not just the function definitions.
    assert "attentionDismissAllBtn.addEventListener('click', () => dismissAllPendingAttention())" in js
    assert "notificationsDismissAllBtn.addEventListener('click', () => dismissAllNotifications())" in js


def test_attention_dismiss_all_reuses_the_single_item_ack() -> None:
    """No new server shape: bulk dismiss is N of the existing ack call."""
    js = _js()
    body = _slice(js, "async function dismissAllPendingAttention", "function dismissAllNotifications")
    assert "handleAttentionAck(id, 'dismissed')" in body


def test_attention_dismiss_all_stays_disabled_until_every_ack_settles() -> None:
    """Each ack re-renders, and the render re-derives disabled from the
    remaining list -- so the first ack landing would re-enable the button
    mid-flight and invite a second racing wave."""
    js = _js()
    body = _slice(js, "async function dismissAllPendingAttention", "function dismissAllNotifications")
    assert "if (dismissAllAttentionInFlight) return;" in body
    assert "} finally {" in body
    assert "dismissAllAttentionInFlight || pendingAttention.length === 0" in js


def test_notification_dismiss_all_is_scoped_to_the_active_filter() -> None:
    js = _js()
    body = _slice(js, "function dismissAllNotifications", "async function handleChatMessageReceipt")
    # Same item set the tray renders from (filter + tray rule), so Dismiss all
    # never touches rows the operator cannot see the card for.
    assert "generalTrayItems().base" in body
    scope = _slice(js, "function generalTrayItems", "async function loadOrionMessages")
    assert "notificationFilter" in scope
    assert "isNotificationTrayItem" in scope
    # Orion's own messages wait for their own Dismiss or Reply.
    assert "!isOrionTrayMessage(n)" in scope


# --- Cognitive Loops panel is gone ------------------------------------------


def test_the_cognitive_loops_panel_and_its_verdict_routes_are_gone() -> None:
    """Attention winner design, patch 2: no human verdict on what Orion attends to. The notify cards
    in the same Pending Attention box stay."""
    html, js = _html(), _js()
    for gone in ("cognitiveLoops", "cognitive-loop-card", "Cognitive Loops"):
        assert gone not in html
    assert "attention/loops" not in js
    assert "CognitiveLoop" not in js
    assert 'id="attentionList"' in html
    routes = (Path(__file__).resolve().parents[1] / "scripts" / "api_routes.py").read_text()
    assert "attention_loops" not in routes


# --- Toggle strip no longer overflows the card -----------------------------


def test_recall_no_write_tts_social_room_strip_wraps() -> None:
    """Recall / No-write / TTS / Social room / Solo used to bleed out of the
    card because the row could not wrap. Since 2026-12-22 the row is the fold
    under "Turn settings"."""
    html = _html()
    outer_open = html.index('<div id="hubTurnSettings"')
    outer_tag = html[outer_open : html.index(">", outer_open) + 1]
    assert "flex-wrap" in outer_tag, outer_tag
    row = html[outer_open:].split("</div>", 1)[0]
    for control in ("recallToggle", "noWriteToggle", "textToSpeechToggle", "socialRoomToggle"):
        assert f'id="{control}"' in row, control


def test_the_actions_half_of_the_strip_wraps_independently() -> None:
    """Presence / Ask Claude / Solo sit in their own wrapping group so a long
    row breaks in a sensible place instead of one ragged line."""
    html = _html()
    # 2026-12-22 (tidier home): Ask Claude sits on the settings line, Solo in the status line above.
    line = _slice(html, 'class="hub-turn-line"', 'id="hubTurnSettings"')
    assert 'id="askClaudeButton"' in line and 'id="gpuLeasesOpen"' in line
    assert 'id="presenceStatusChip"' in _slice(html, 'id="operatorToolsBar"', 'id="hubChatMenu"')
    css = (REPO_ROOT / "services/orion-hub/static/css/hub-home.css").read_text(encoding="utf-8")
    for rule in (".hub-turn-line {", ".hub-chat-status, .hub-chat-status__dots, .hub-chat-status__more {"):
        assert "flex-wrap: wrap" in css.split(rule, 1)[1].split("}", 1)[0], rule


# --- Outreach provenance "why I spoke" -------------------------------------


def test_outreach_handler_passes_provenance_into_append_message() -> None:
    js = _js()
    # The orion_outreach branch must forward the capsule.
    assert "outreach_provenance: d.outreach_provenance" in js or "outreachProvenance: d.outreach_provenance" in js


def test_append_message_builds_why_i_spoke_details_for_outreach_provenance() -> None:
    js = _js()
    body = _slice(js, "function appendMessage(", "function collectConversationTurnsUpTo")
    assert "why I spoke" in body
    assert "om-outreach-why" in body
    assert "summary_line" in body or "summaryLine" in body
    assert "prompt_text" in body or "promptText" in body


# --- Voice box collapses when idle -----------------------------------------


def test_voice_box_starts_collapsed_and_opens_only_for_playback() -> None:
    assert "hidden" in _classes(_html(), "visualizerContainer")
    js = _js()
    assert "setVoiceBoxVisible(true);\n        drawVisualizer();" in js
    # every playback exit funnels through processAudioQueue / interrupt
    assert "if (!isPlayingAudio && !audioQueue.length) setVoiceBoxVisible(false);" in js
    assert "setVoiceBoxVisible(false);\n      updateStatusBasedOnState();" in js


# --- EKG drawer + harness modal button + asks cap --------------------------


def test_ekg_card_is_a_drawer_with_toggle_rail_and_script() -> None:
    html = _html()
    for needle in ('id="ekgDrawer"', 'id="ekgDrawerToggle"', 'id="ekgDrawerRail"', "hub-ekg-drawer.js", "hub-chat-card"):
        assert needle in html, needle
    assert "md:w-1/2" not in html.split('id="appPanels"')[1].split("Oríon + Juniper")[0]
    assert "hub-ekg-drawer w-full" not in html  # w-full would beat the md width rule


def test_harness_trace_becomes_a_modal_button_not_an_inline_card() -> None:
    js = _js()
    body = _slice(js, "function addHarnessButton(", "// ── Chat attachments")
    assert "openChatMessageExpandModal('FCC harness'" in body
    assert "bindLiveClaudeTracePanel" in body
    assert "cloneNode(true)" in body
    assert "if (panel) addHarnessButton(messageEl, panel);" in js
    trace = (REPO_ROOT / "services/orion-hub/static/js/agent-claude-trace.js").read_text(encoding="utf-8")
    assert "panel.parentNode.removeChild(panel)" in trace
    assert "insertBefore(panel, beforeEl)" not in trace


def test_asks_list_scrolls_and_is_capped_at_two() -> None:
    assert "overflow-y-auto" in _classes(_html(), "visionAsksList")
    js = (REPO_ROOT / "services/orion-hub/static/js/vision-asks.js").read_text(encoding="utf-8")
    assert "capVisibleAsks(doc.defaultView, list)" in js
