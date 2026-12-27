from app.serial_protocol import (
    BootBanner,
    HelloReply,
    MotorAck,
    MotorNak,
    Senses,
    Telemetry,
    format_motor_v2,
    format_stop,
    parse_line,
)


def test_parse_v1_telemetry_still_recognised():
    t = parse_line("mode=pi steer=0 throttle=0 left=45 right=45")
    assert t == Telemetry(mode="pi", steer=0, throttle=0, left=45, right=45)
    assert t.proto == 1


def test_parse_v2_lines():
    t = parse_line("t mode=pi steer=0 throttle=0 left=40 right=40 seq=3 session=1a2b3c4d fault=0 estop=nf up=99")
    assert t.proto == 2 and t.seq == 3 and t.session == "1a2b3c4d" and t.estop == "nf"
    assert parse_line("boot orion-body-uno v2.0 proto=2 session=1a2b3c4d reset=wdt") == BootBanner(
        version="v2.0", proto=2, session="1a2b3c4d", reset="wdt")
    assert parse_line("boot orion-body-uno v1.2") == BootBanner(version="v1.2")
    assert parse_line("hello proto=2 fw=v2.0 session=1a2b3c4d last_seq=0 fault=2 estop=nf") == HelloReply(
        proto=2, fw="v2.0", session="1a2b3c4d", last_seq=0, fault=2, estop="nf")
    assert parse_line("ack m 3 abc 40 40 200") == MotorAck(left=40, right=40, ttl_ms=200, seq=3, cmd_id="abc")
    assert parse_line("nak m 3 abc replay") == MotorNak(seq=3, cmd_id="abc", reason="replay")
    assert parse_line("ok stop") == "ok_stop"


def _s(body: str) -> str:
    """A sensor line with the xor the firmware puts at its end."""
    x = 0
    for byte in body.encode():
        x ^= byte
    return f"{body} x={x:02x}"


def test_parse_the_sensor_line():
    assert parse_line(_s("s dist=42 line=610,598,-1 acc=12,-30,1004 gyr=1,-2,35 volt=700 up=99")) == Senses(
        dist_cm=42, line=(610, 598, None), acc_mg=(12, -30, 1004), gyr_dps=(1, -2, 35), volt_raw=700, up_ms=99)
    far = parse_line(_s("s dist=far line=0,0,0 acc=nf gyr=nf volt=0 up=1"))
    assert (far.dist_cm, far.acc_mg, far.gyr_dps) == (-1, None, None), "far is -1, never 0"
    assert parse_line(_s("s dist=nf line=0,0,0 acc=nf gyr=nf volt=0 up=1")).dist_cm is None
    # Two lines run together on the wire is not a reading.
    assert parse_line("s dist=4 line=0,0,0 acc=nf gyr=nf volt=0 up=1t mode=pi") is None


def test_a_sensor_line_damaged_on_the_wire_is_not_a_reading():
    whole = _s("s dist=142 line=610,598,601 acc=12,-30,1004 gyr=1,-2,35 volt=700 up=99")
    assert parse_line(whole).dist_cm == 142
    for i in range(len(whole)):
        assert parse_line(whole[:i] + whole[i + 1:]) is None, f"lost byte {i}: {whole[i]!r}"
    # Whole on the wire, but no sensor can read it.
    for bad in ("s dist=211 line=0,0,0 acc=nf gyr=nf volt=0 up=1", "s dist=4 line=0,1024,0 acc=nf gyr=nf volt=0 up=1",
                "s dist=4 line=0,0,0 acc=nf gyr=nf volt=1024 up=1"):
        assert parse_line(_s(bad)) is None, bad


def test_the_widest_sensor_line_reaches_the_reader_whole():
    """The firmware's buffer is 160 bytes (OUT_MAX) and the Pi's reader gives a line up only past 4096. The port hands
    lines over in pieces."""
    import os

    from app.transport import SerialTransport

    line = _s("s dist=206 line=1023,1023,1023 acc=-2000,-2000,-2000 gyr=-500,-500,-500 volt=1023 up=4294967295")
    assert len(line) == 100
    r, w = os.pipe()
    port = SerialTransport("unused", 115200)
    port.fd = r
    try:
        got = []
        for piece in (line[:7], line[7:64], line[64:] + "\n"):
            os.write(w, piece.encode())
            got += port.read_lines(0.5)
    finally:
        os.close(w)
        port.close()
    assert got == [line]
    assert parse_line(got[0]) == Senses(dist_cm=206, line=(1023,) * 3, acc_mg=(-2000,) * 3, gyr_dps=(-500,) * 3,
                                        volt_raw=1023, up_ms=4294967295)


def test_format_motor_v2_ok_and_rejects():
    assert format_motor_v2("1a2b3c4d", 1, "abc", 10, -10, 200) == b"m 1a2b3c4d 1 abc 10 -10 200\n"
    assert format_stop() == b"stop\n"
    for bad in [("1a2b3c4d", 1, "abc", 999, 0, 200), ("1a2b3c4d", 1, "abc", 0, 0, 20),
                ("zz", 1, "abc", 0, 0, 200), ("1a2b3c4d", 0, "abc", 0, 0, 200),
                ("1a2b3c4d", 1, "bad id", 0, 0, 200)]:
        try:
            format_motor_v2(*bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_unknown_passthrough_err():
    assert parse_line("err overflow") == "err overflow"
    assert parse_line("") is None
    assert parse_line("noise") is None
