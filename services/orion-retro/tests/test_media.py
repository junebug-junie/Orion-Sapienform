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


def test_media_probe_skips_odd_frame_decimation_once_warmed_and_handles_padded_decimation():
    # Warmup (empty video) captures even when capture_video is False so the first picture arrives.
    width, height = 640, 2
    pitch_px = 644  # 16 bytes of row padding past 640*4
    buf = (C.c_uint32 * (pitch_px * height))()
    for y in range(height):
        for x in range(width):
            buf[y * pitch_px + x] = y * 1000 + x
        buf[y * pitch_px + width] = 0xDEADBEEF

    p = MediaProbe.__new__(MediaProbe)
    p.pixel_format = 1; p.error = None; p.video_frames = 0; p.frame_hash = None
    p.video = b''; p.geometry = (0, 0); p.capture_video = False
    p._video(C.addressof(buf), width, height, pitch_px * 4)
    assert p.geometry == (320, 2) and p.video_frames == 1
    got = memoryview(p.video).cast('I')
    assert got[0] == 0 and got[1] == 2 and got[320] == 1000 and got[321] == 1002

    # Once warmed up, capture_video=False skips decimation work on >512 px frames.
    buf[0] = 999999
    p._video(C.addressof(buf), width, height, pitch_px * 4)
    assert p.video_frames == 2 and memoryview(p.video).cast('I')[0] == 0

    # On the next published frame (capture_video=True), new pixels are decimated.
    p.capture_video = True
    p._video(C.addressof(buf), width, height, pitch_px * 4)
    assert p.video_frames == 3 and memoryview(p.video).cast('I')[0] == 999999
