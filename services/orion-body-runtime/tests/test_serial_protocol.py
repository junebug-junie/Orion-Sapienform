from app.serial_protocol import (
    BootBanner,
    MotorAck,
    Telemetry,
    format_motor,
    format_stop,
    parse_line,
)


def test_parse_telemetry():
    t = parse_line("mode=pi steer=0 throttle=0 left=45 right=45")
    assert t == Telemetry(mode="pi", steer=0, throttle=0, left=45, right=45)


def test_parse_boot():
    b = parse_line("boot orion-body-uno v1.1")
    assert b == BootBanner(version="v1.1")


def test_parse_ok_m_and_stop():
    assert parse_line("ok m 50 50 250") == MotorAck(left=50, right=50, ttl_ms=250)
    assert parse_line("ok stop") == "ok_stop"


def test_format_motor_clamps():
    assert format_motor(999, -999, 5) == b"m 120 -120 20\n"
    assert format_motor(10, 10, 5000) == b"m 10 10 1000\n"
    assert format_stop() == b"stop\n"


def test_unknown_passthrough_err():
    assert parse_line("err overflow") == "err overflow"
    assert parse_line("") is None
    assert parse_line("noise") is None
