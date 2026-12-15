"""Chat-card Sonification pill: play toggle + modal borrowing the cabinet instrument panel."""

from __future__ import annotations

from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
INDEX = HUB / "templates" / "index.html"
APP_JS = HUB / "static" / "js" / "app.js"
PILL_JS = HUB / "static" / "js" / "cabinet-sonification-pill.js"
INSTRUMENT_JS = HUB / "static" / "js" / "cabinet-sonification.js"
SENSORS_JS = HUB / "static" / "js" / "cabinet-sensors.js"


def _html() -> str:
    return INDEX.read_text(encoding="utf8")


def test_sonification_pill_sits_left_of_cabinet_audio_in_chat_card_row() -> None:
    html = _html()
    # One pill, two actions: a play toggle and the modal trigger, side by side.
    assert 'id="sonificationPill"' in html
    row = html.split('id="visualizerContainer"', 1)[1].split('id="conversation"', 1)[0]
    assert 'id="sonificationPlay"' in row
    assert 'id="sonificationOpenModal"' in row
    assert row.index('id="sonificationPill"') < row.index('id="sonificationPlay"')
    assert row.index('id="sonificationPlay"') < row.index('id="sonificationOpenModal"')
    assert 'id="cabinetAudioButton"' in row
    assert row.index('id="sonificationPill"') < row.index('id="cabinetAudioButton"')


def test_play_button_is_a_toggle_and_options_opens_the_modal() -> None:
    html = _html()
    play_tag = html.split('id="sonificationPlay"', 1)[1].split(">", 1)[0]
    assert 'aria-pressed="false"' in play_tag
    # The label the JS toggles, plus the two icons it swaps.
    assert 'id="sonificationPlayLabel">Play</span>' in html
    assert 'id="sonificationIconPlay"' in html and 'id="sonificationIconStop"' in html
    options = html.split('id="sonificationOpenModal"', 1)[1].split(">", 1)[0]
    assert 'aria-haspopup="dialog"' in options


def test_sonification_modal_borrows_the_one_instrument_panel_never_clones_it() -> None:
    html = _html()
    # Exactly one instrument panel: the modal borrows it, same contract as recallModeSelect.
    assert html.count('id="cabinetSonification"') == 1
    for element_id in (
        "sonificationModalRoot",
        "sonificationModalBackdrop",
        "sonificationModalDialog",
        "sonificationModalClose",
        "sonificationModalBody",
    ):
        assert f'id="{element_id}"' in html
    js = PILL_JS.read_text(encoding="utf8")
    assert "modalBody.appendChild(host)" in js
    assert "mark.parentNode.insertBefore(host, mark)" in js
    # The modal is a dialog and closes by button, backdrop, and Escape.
    dialog = html.split('id="sonificationModalDialog"', 1)[1].split(">", 1)[0]
    assert 'role="dialog"' in dialog and 'aria-modal="true"' in dialog
    assert "event.key === 'Escape'" in js


def test_play_starts_live_without_the_modal_and_the_modal_never_touches_playback() -> None:
    js = PILL_JS.read_text(encoding="utf8")
    sensors = SENSORS_JS.read_text(encoding="utf8")
    # Play arms the poller latest-only (no history fetches) and arms Listen once a fresh
    # payload lands, retrying for as long as playback is wanted -- modal open or not.
    assert "activateLatest" in js
    assert "instrument.listen()" in js
    assert "watchInstrument(instrument)" in js
    # The watcher belongs to `wanted`, not the modal: close() must not stop sound.
    assert "if (!wanted) stopWatch();" in js
    # Checked on the whole close() body, so no spelling of a stop call slips past.
    close_body = js.split("function close() {", 1)[1].split("playButton.addEventListener", 1)[0]
    assert "instrument" not in close_body and "stop(" not in close_body
    # The sensors module exposes the last payload, a history-free arm, and keeps polling
    # while the modal holds the panel or the pill wants sound.
    assert "getLatest: function ()" in sensors
    assert "activateLatest: activateLatest," in sensors
    assert "ensureSensorHistory: ensureSensorHistory," in sensors
    assert "modalHoldsPanel()" in sensors
    assert "pillWantsPlayback()" in sensors


def test_playback_survives_the_guards_that_stop_an_off_screen_panel() -> None:
    # Two guards stop playback when the panel is not visible; pill playback runs with
    # the Cabinet section hidden and nothing open, so both need the pill exemption.
    instr = INSTRUMENT_JS.read_text(encoding="utf8")
    assert "pillWants()" in instr
    assert "!visible() && !pillWants()" in instr
    sensors = SENSORS_JS.read_text(encoding="utf8")
    # deactivate() must not starve a wanted pill (live sound dies a beat after its feed).
    assert 'if (pillWantsPlayback() || modalHoldsPanel()) return;' in sensors


def test_pill_reports_why_playback_is_silent_and_stops_are_respected_everywhere() -> None:
    html = _html()
    js = PILL_JS.read_text(encoding="utf8")
    # The modal has its own status line for the cases the borrowed panel's own status
    # can't show: sensors dark, or Listen never armed. With nothing open, the same
    # reason rides on the play button's title.
    assert 'id="sonificationModalNotice"' in html
    assert 'aria-live="polite"' in html.split('id="sonificationModalNotice"', 1)[1].split(">", 1)[0]
    assert "NOTICE_STALE" in js and "NOTICE_AUDIO" in js
    # A Stop in the borrowed panel clears wanted too, so it sticks with the modal closed.
    assert "closest('button, select, input')" in js
    assert "el.id === 'cabinetSoundStop'" in js
    assert "el.id === 'cabinetSoundListen'" in js
    # The arm budget counts consecutive failures, so a confirmed arm clears it rather
    # than a long session running out and blaming audio after four good recoveries.
    assert "armAttempts = 0; return;" in js


def test_history_mode_from_the_modal_loads_history_on_demand() -> None:
    instr = INSTRUMENT_JS.read_text(encoding="utf8")
    # The pill arms without history, so switching the mode select to history asks for
    # it explicitly instead of opening on an empty buffer.
    assert "ensureSensorHistory()" in instr
    assert "cabinetSoundMode').onchange" in instr


def test_pill_script_loads_after_the_instrument_it_wraps() -> None:
    html = _html()
    assert (
        html.index("/static/js/cabinet-sonification.js")
        < html.index("/static/js/cabinet-sonification-pill.js")
    )
    # app.js scroll-lock knows the modal, like every other chat-card modal.
    app = APP_JS.read_text(encoding="utf8")
    assert "isModalVisible(sonificationModalRoot)" in app
