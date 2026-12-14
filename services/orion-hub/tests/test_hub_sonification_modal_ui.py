"""Chat-card Sonification button + modal borrowing the cabinet instrument panel."""

from __future__ import annotations

from pathlib import Path

HUB = Path(__file__).resolve().parents[1]
INDEX = HUB / "templates" / "index.html"
APP_JS = HUB / "static" / "js" / "app.js"
MODAL_JS = HUB / "static" / "js" / "cabinet-sonification-modal.js"
INSTRUMENT_JS = HUB / "static" / "js" / "cabinet-sonification.js"
SENSORS_JS = HUB / "static" / "js" / "cabinet-sensors.js"


def _html() -> str:
    return INDEX.read_text(encoding="utf8")


def test_sonification_button_sits_left_of_cabinet_audio_in_chat_card_row() -> None:
    html = _html()
    assert '>Sonification</button>' in html
    # Both buttons live between the header card and the conversation div.
    row = html.split('id="visualizerContainer"', 1)[1].split('id="conversation"', 1)[0]
    assert 'id="sonificationOpenModal"' in row
    assert 'id="cabinetAudioButton"' in row
    assert row.index('id="sonificationOpenModal"') < row.index('id="cabinetAudioButton"')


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
    js = MODAL_JS.read_text(encoding="utf8")
    assert "modalBody.appendChild(host)" in js
    assert "mark.parentNode.insertBefore(host, mark)" in js
    # The modal is a dialog and closes by button, backdrop, and Escape.
    dialog = html.split('id="sonificationModalDialog"', 1)[1].split(">", 1)[0]
    assert 'role="dialog"' in dialog and 'aria-modal="true"' in dialog
    assert "event.key === 'Escape'" in js


def test_opening_the_modal_starts_live_playback_at_defaults() -> None:
    js = MODAL_JS.read_text(encoding="utf8")
    sensors = SENSORS_JS.read_text(encoding="utf8")
    # Opening arms the poller latest-only (no history fetches) and arms Listen once a
    # fresh payload lands, retrying for as long as the modal stays open.
    assert "activateLatest" in js
    assert "instrument.setMode('live')" in js
    assert "instrument.listen()" in js
    assert "watchInstrument(instrument)" in js
    # The sensors module exposes the last payload, a history-free arm, and keeps polling
    # while the modal holds the panel, so a chat-card open arms without waiting on the tab.
    assert "getLatest: function ()" in sensors
    assert "activateLatest: activateLatest," in sensors
    assert "ensureSensorHistory: function ()" in sensors
    assert "modalHoldsPanel()" in sensors


def test_modal_reports_why_playback_is_silent_and_restores_prior_state() -> None:
    html = _html()
    js = MODAL_JS.read_text(encoding="utf8")
    # The modal has its own status line for the cases the borrowed panel's own status
    # can't show: sensors dark, or Listen never armed.
    assert 'id="sonificationModalNotice"' in html
    assert 'aria-live="polite"' in html.split('id="sonificationModalNotice"', 1)[1].split(">", 1)[0]
    assert "NOTICE_STALE" in js and "NOTICE_AUDIO" in js
    # Closing hands the instrument back the mode (and running playback) it had before.
    assert "prior = {mode: instrument.mode, playing:" in js
    assert "instrument.setMode(prior.mode)" in js
    # Her own interaction ends auto-arming, so a deliberate Stop sticks -- but only a
    # real control counts (a stray click on panel prose must not end recovery for the
    # session), and Listen is the one control that hands auto-recovery back.
    assert "closest('button, select, input')" in js
    assert "el.id === 'cabinetSoundListen'" in js
    # The arm budget counts consecutive failures, so a confirmed arm clears it rather
    # than a long session running out and blaming audio after four good recoveries.
    assert "armAttempts = 0; return;" in js


def test_history_mode_from_the_modal_loads_history_on_demand() -> None:
    instr = INSTRUMENT_JS.read_text(encoding="utf8")
    # The modal arms without history, so switching the mode select to history asks for
    # it explicitly instead of opening on an empty buffer.
    assert "ensureSensorHistory()" in instr
    assert "cabinetSoundMode').onchange" in instr


def test_modal_script_loads_after_the_instrument_it_wraps() -> None:
    html = _html()
    assert (
        html.index("/static/js/cabinet-sonification.js")
        < html.index("/static/js/cabinet-sonification-modal.js")
    )
    # app.js scroll-lock knows the modal, like every other chat-card modal.
    app = APP_JS.read_text(encoding="utf8")
    assert "isModalVisible(sonificationModalRoot)" in app
