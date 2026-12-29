import ctypes as C
import json
import queue
import struct
import zlib
from types import SimpleNamespace
from app.media import MediaProbe, MediaSlot, compress
import multiprocessing as mp
import pytest


def test_callback_copy_survives_native_buffer_reuse_and_queue_pressure():
    p=MediaProbe.__new__(MediaProbe)
    p.pixel_format=2;p.error=None;p.video_frames=0;p.audio_samples=0;p.pcm=bytearray()
    p.av=SimpleNamespace(timing=SimpleNamespace(sample_rate=48000))
    pixels=(C.c_uint16*4)(0xf800,0x07e0,0x001f,0xffff)
    p._video(C.addressof(pixels),2,2,4)
    audio=(C.c_int16*4)(123,-123,456,-456)
    p._audio_batch(audio,2)
    pixels[0]=0;audio[0]=0
    q=queue.Queue(1);p.publish(q,2);p.publish(q,4)
    raw=zlib.decompress(compress(q.get_nowait()));n=struct.unpack('!I',raw[:4])[0]
    header=json.loads(raw[4:4+n]);data=raw[4+n:]
    assert header['sample_end']==2 and header['audio_frames']==2
    assert struct.unpack('<H',data[:2])[0]==0xf800
    assert struct.unpack('<h',data[8:10])[0]==123
    assert p.pcm==b'' and q.empty()


def test_publish_emits_nothing_until_the_core_produces_a_picture():
    # Live 2026-11-21: Mupen64Plus/Angrylion emits no video for its first ~64 frames. The
    # unguarded publish sent width=0 packets; the browser threw on a 0x0 image, closed the
    # socket, and paused the session before the renderer ever warmed up (every N64 game).
    p=MediaProbe.__new__(MediaProbe)
    p.pixel_format=1;p.error=None;p.video_frames=0;p.audio_samples=0
    p.video=b'';p.pcm=bytearray();p.geometry=(0,0)
    p.av=SimpleNamespace(timing=SimpleNamespace(sample_rate=48000))
    audio=(C.c_int16*4)(123,-123,456,-456)
    p._audio_batch(audio,2)
    q=queue.Queue(1)
    p.publish(q,2);p.publish(q,4)
    # No packet, and the buffered audio drains: skipping the publish without draining
    # trips media_audio_limit in ~30 frames and kills the core instead (measured live).
    assert q.empty() and p.pcm==b''
    # The first real picture publishes normally on the next even frame.
    pixels=(C.c_uint32*4)(0xf800,0x07e0,0x001f,0xffff)
    p._video(C.addressof(pixels),2,2,8)
    p.publish(q,6)
    raw=zlib.decompress(compress(q.get_nowait()));n=struct.unpack('!I',raw[:4])[0]
    header=json.loads(raw[4:4+n])
    assert header['width']==2 and header['height']==2 and header['video_bytes']==16


def _die_while_writing(slot):
    import os
    import signal
    slot.lock.acquire()
    # Simulate a native writer dying with an incomplete packet.
    slot.size.value = 128
    os.kill(os.getpid(), signal.SIGKILL)


def _read_after_writer_death(slot, result):
    try: slot.get_nowait()
    except queue.Empty: result.set()


def test_media_slot_is_bounded_and_copies_packets():
    slot=MediaSlot(mp.get_context('spawn'))
    data=bytearray(b'first')
    slot.put_nowait(data);data[0]=0
    with pytest.raises(queue.Full):slot.put_nowait(b'second')
    assert slot.get_nowait()==b'first'
    with pytest.raises(queue.Empty):slot.get_nowait()
    with pytest.raises(queue.Full):slot.put_nowait(b'x'*(slot.CAPACITY+1))
    slot.put_nowait(b'next')
    assert slot.get_nowait()==b'next'


def test_killed_media_writer_cannot_block_reader():
    ctx=mp.get_context('spawn');slot=MediaSlot(ctx);result=ctx.Event()
    writer=ctx.Process(target=_die_while_writing,args=(slot,))
    reader=ctx.Process(target=_read_after_writer_death,args=(slot,result))
    writer.start()
    try:
        writer.join(3)
        assert writer.exitcode==-9
        reader.start()
        reader.join(3)
        assert not reader.is_alive(),'media receive blocked after writer death'
        assert result.is_set(),'incomplete packet was treated as valid media'
    finally:
        for process in (writer,reader):
            if process.pid:
                if process.is_alive():process.kill()
                process.join(1)


def test_media_probe_defers_frame_hash_and_matches_core_probe_digest():
    from orion.retro.probe import CoreProbe

    pixels = (C.c_uint32 * 8)(1, 2, 3, 4, 5, 6, 7, 8)
    core = CoreProbe.__new__(CoreProbe)
    core.pixel_format = 1; core.error = None; core.video_frames = 0; core.frame_hash = None
    core._video(C.addressof(pixels), 4, 2, 16)

    media = MediaProbe.__new__(MediaProbe)
    media.pixel_format = 1; media.error = None; media.video_frames = 0; media.frame_hash = None
    media.video = b''; media.geometry = (0, 0)
    media._video(C.addressof(pixels), 4, 2, 16)
    # Streaming _video must not pay SHA-256 on every 60 Hz frame.
    assert media.frame_hash is None and media.video_frames == 1
    assert media.refresh_frame_hash() == core.frame_hash
    # A second read without a new frame returns the cached digest without rehashing.
    assert media._hash_dirty is False and media.refresh_frame_hash() == core.frame_hash
    # A subsequent video frame clears frame_hash to None so step() never returns a stale digest.
    pixels[0] = 99
    media._video(C.addressof(pixels), 4, 2, 16)
    assert media.frame_hash is None and media._hash_dirty is True
    assert media.refresh_frame_hash() != core.frame_hash


def test_core_probe_fast_hash_matches_padded_pitch_excluding_padding():
    from orion.retro.probe import CoreProbe

    # 2x2 XRGB8888: row_size = 8 bytes, padded pitch = 12 bytes (1 trailing garbage uint32/row).
    contig = (C.c_uint32 * 4)(10, 20, 30, 40)
    padded = (C.c_uint32 * 6)(10, 20, 0xDEADBEEF, 30, 40, 0xCAFEBABE)
    c1 = CoreProbe.__new__(CoreProbe)
    c1.pixel_format = 1; c1.error = None; c1.video_frames = 0; c1.frame_hash = None
    c1._video(C.addressof(contig), 2, 2, 8)
    c2 = CoreProbe.__new__(CoreProbe)
    c2.pixel_format = 1; c2.error = None; c2.video_frames = 0; c2.frame_hash = None
    c2._video(C.addressof(padded), 2, 2, 12)
    assert c1.frame_hash == c2.frame_hash and c1.frame_hash is not None


def test_media_probe_handles_padded_and_odd_width_and_16bit_decimation():
    # Padded sx==1 (no decimation): row padding must be excluded.
    p1 = MediaProbe.__new__(MediaProbe)
    p1.pixel_format = 1; p1.error = None; p1.video_frames = 0; p1.frame_hash = None
    p1.video = b''; p1.geometry = (0, 0)
    padded_small = (C.c_uint32 * 6)(10, 20, 0xDEADBEEF, 30, 40, 0xCAFEBABE)
    p1._video(C.addressof(padded_small), 2, 2, 12)
    assert p1.geometry == (2, 2) and list(memoryview(p1.video).cast('I')) == [10, 20, 30, 40]

    # Odd width > 512 with sy==1 and pitch==size: must slice per-row, never flat 1D [::2]
    # which would misalign odd rows and produce fewer bytes than geometry expects.
    width, height = 639, 2
    odd_buf = (C.c_uint32 * (width * height))()
    for y in range(height):
        for x in range(width):
            odd_buf[y * width + x] = y * 1000 + x
    p_odd = MediaProbe.__new__(MediaProbe)
    p_odd.pixel_format = 1; p_odd.error = None; p_odd.video_frames = 0; p_odd.frame_hash = None
    p_odd.video = b''; p_odd.geometry = (0, 0)
    p_odd._video(C.addressof(odd_buf), width, height, width * 4)
    assert p_odd.geometry == (320, 2) and len(p_odd.video) == 320 * 2 * 4
    got_odd = memoryview(p_odd.video).cast('I')
    assert got_odd[0] == 0 and got_odd[319] == 638 and got_odd[320] == 1000 and got_odd[639] == 1638

    # Padded 16-bit pixel formats (0=0RGB1555, 2=RGB565) with sx==2 decimation.
    for fmt in (0, 2):
        w, h, pitch_px = 640, 2, 644
        buf16 = (C.c_uint16 * (pitch_px * h))()
        for y in range(h):
            for x in range(w):
                buf16[y * pitch_px + x] = (y * 1000 + x) & 0xFFFF
            buf16[y * pitch_px + w] = 0xDEAD
        p16 = MediaProbe.__new__(MediaProbe)
        p16.pixel_format = fmt; p16.error = None; p16.video_frames = 0; p16.frame_hash = None
        p16.video = b''; p16.geometry = (0, 0)
        p16._video(C.addressof(buf16), w, h, pitch_px * 2)
        assert p16.geometry == (320, 2) and len(p16.video) == 320 * 2 * 2
        got16 = memoryview(p16.video).cast('H')
        assert got16[0] == 0 and got16[1] == 2 and got16[320] == 1000 and got16[321] == 1002


def test_media_probe_restore_clears_dirty_hash_and_dupe_frame_keeps_digest(monkeypatch):
    from orion.retro.probe import CoreProbe

    pixels = (C.c_uint32 * 4)(1, 2, 3, 4)
    p = MediaProbe.__new__(MediaProbe)
    p.pixel_format = 1; p.error = None; p.video_frames = 0; p.frame_hash = None
    p.video = b''; p.geometry = (0, 0)
    p._video(C.addressof(pixels), 2, 2, 8)
    first_hash = p.refresh_frame_hash()
    assert first_hash is not None and p._hash_dirty is False

    # Duplicate frame (data == 0) preserves video and digest without marking dirty.
    p._video(0, 2, 2, 8)
    assert p._hash_dirty is False and p.refresh_frame_hash() == first_hash

    # After restore(), refresh_frame_hash() must return None instead of the stale pre-load frame.
    p._video(C.addressof(pixels), 2, 2, 8)
    assert p._hash_dirty is True
    monkeypatch.setattr(CoreProbe, 'restore', lambda self, state: setattr(self, 'frame_hash', None))
    p.restore(b'state')
    assert p._hash_dirty is False and p.refresh_frame_hash() is None
