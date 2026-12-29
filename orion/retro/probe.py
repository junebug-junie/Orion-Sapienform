"""Small libretro ABI-v1 probe for operator-supplied, trusted cores and ROMs.

This is an offline benchmark, NOT a sandbox or a deployable game service.
Run native cores in an isolated unprivileged environment without credentials.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import math
from pathlib import Path


class GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p),
                ("size", C.c_size_t), ("meta", C.c_char_p)]


class SystemInfo(C.Structure):
    _fields_ = [("name", C.c_char_p), ("version", C.c_char_p),
                ("extensions", C.c_char_p), ("need_fullpath", C.c_bool),
                ("block_extract", C.c_bool)]


class Geometry(C.Structure):
    _fields_ = [("base_width", C.c_uint), ("base_height", C.c_uint),
                ("max_width", C.c_uint), ("max_height", C.c_uint),
                ("aspect_ratio", C.c_float)]


class Timing(C.Structure):
    _fields_ = [("fps", C.c_double), ("sample_rate", C.c_double)]


class AVInfo(C.Structure):
    _fields_ = [("geometry", Geometry), ("timing", Timing)]


class Variable(C.Structure):
    _fields_ = [("key", C.c_char_p), ("value", C.c_char_p)]


Environment = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
Video = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
Audio = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
AudioBatch = C.CFUNCTYPE(C.c_size_t, C.POINTER(C.c_int16), C.c_size_t)
Poll = C.CFUNCTYPE(None)
Input = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)
# printf-style; the varargs are ignored (safe on the SysV/x86-64 ABI) and nothing is logged.
Log = C.CFUNCTYPE(None, C.c_int, C.c_char_p)


class LogCallback(C.Structure):
    _fields_ = [("log", Log)]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CoreProbe:
    """Own exactly one native core in a dedicated process; caller owns pacing."""
    overrides: dict = {}
    _scratch = None

    def __init__(self, core: Path, rom: Path, options=None, scratch=None, warm_restore=False):
        """options: core option overrides, applied over each declared default.
        scratch: a private writable directory, given only to cores that need a
        system/save directory and a log callback (N64); other cores keep refusing both.
        warm_restore: the core refuses retro_unserialize until one frame has run (N64)."""
        self.warm_restore = warm_restore
        self.frames_run = 0
        core, rom = core.resolve(strict=True), rom.resolve(strict=True)
        if rom.suffix.lower() not in {".nes", ".sfc", ".smc", ".n64", ".z64", ".v64"}:
            raise ValueError("only NES/SNES/N64 content is supported")
        if not 0 < rom.stat().st_size <= 64 * 1024 * 1024:
            raise ValueError("ROM must be nonempty and at most 64 MiB")
        self.identity = {"core_sha256": digest(core), "rom_sha256": digest(rom)}
        self.lib = C.CDLL(str(core))
        self.initialized = self.loaded = False
        self.buttons = (0, 0)
        self.axes = ((0, 0, 0, 0), (0, 0, 0, 0))  # left x/y, right x/y per port
        self.overrides = {k.encode(): v.encode() for k, v in (options or {}).items()}
        self._scratch = None
        if scratch is not None:
            scratch = Path(scratch); scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._scratch = C.c_char_p(str(scratch).encode())
        self._log = LogCallback(Log(lambda level, fmt: None))
        self.pixel_format = 0  # ABI default: 0RGB1555
        self.video_frames = self.audio_samples = 0
        self.frame_hash = None
        self.error = None
        self.options: dict[bytes, bytes] = {}
        self.unsupported: set[int] = set()
        self._callbacks = [Environment(self._environment), Video(self._video),
                           Audio(self._audio), AudioBatch(self._audio_batch),
                           Poll(lambda: None), Input(self._input)]
        signatures = {
            "retro_api_version": (C.c_uint, []),
            "retro_get_system_info": (None, [C.POINTER(SystemInfo)]),
            "retro_get_system_av_info": (None, [C.POINTER(AVInfo)]),
            "retro_init": (None, []), "retro_deinit": (None, []),
            "retro_load_game": (C.c_bool, [C.POINTER(GameInfo)]),
            "retro_unload_game": (None, []), "retro_run": (None, []),
            "retro_set_controller_port_device": (None, [C.c_uint, C.c_uint]),
            "retro_serialize_size": (C.c_size_t, []),
            "retro_serialize": (C.c_bool, [C.c_void_p, C.c_size_t]),
            "retro_unserialize": (C.c_bool, [C.c_void_p, C.c_size_t]),
        }
        for name, (result, args) in signatures.items():
            function = getattr(self.lib, name)
            function.restype, function.argtypes = result, args
        if self.lib.retro_api_version() != 1:
            raise ValueError("unsupported libretro ABI")
        for name, callback in zip(("environment", "video_refresh", "audio_sample",
                                   "audio_sample_batch", "input_poll", "input_state"), self._callbacks):
            function = getattr(self.lib, f"retro_set_{name}")
            function.argtypes, function.restype = [type(callback)], None
            function(callback)
        try:
            self.lib.retro_init()
            self.initialized = True
            info = SystemInfo()
            self.lib.retro_get_system_info(C.byref(info))
            extensions = (info.extensions or b"").decode().split("|")
            if rom.suffix[1:].lower() not in extensions:
                raise ValueError("core does not advertise the ROM extension")
            self.identity.update(core_name=(info.name or b"").decode(),
                                 core_version=(info.version or b"").decode())
            self._rom_data = None if info.need_fullpath else C.create_string_buffer(rom.read_bytes())
            self._path = str(rom).encode()
            game = GameInfo(self._path, C.cast(self._rom_data, C.c_void_p), rom.stat().st_size, None)
            if not self.lib.retro_load_game(C.byref(game)):
                raise ValueError("core rejected ROM")
            self.loaded = True
            self.av = AVInfo()
            self.lib.retro_get_system_av_info(C.byref(self.av))
            if not (math.isfinite(self.av.timing.fps) and 1 <= self.av.timing.fps <= 240
                    and math.isfinite(self.av.timing.sample_rate)
                    and 1000 <= self.av.timing.sample_rate <= 192000):
                raise ValueError("invalid core timing")
            for port in (0, 1):
                self.lib.retro_set_controller_port_device(port, 1)
        except BaseException:
            self.close()
            raise

    def _environment(self, command, data):
        # Only callbacks implemented here return true. No VFS, host directories,
        # hardware context, network, logging, or speculative capabilities.
        if command == 3 and data:  # GET_CAN_DUPE
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if command == 10 and data:  # SET_PIXEL_FORMAT
            value = C.cast(data, C.POINTER(C.c_int))[0]
            if value in (0, 1, 2):
                self.pixel_format = value
                return True
            return False
        if command in (9, 31) and data and self._scratch is not None:  # GET_SYSTEM/SAVE_DIRECTORY
            C.cast(data, C.POINTER(C.c_char_p))[0] = self._scratch
            return True
        if command == 27 and data and self._scratch is not None:  # GET_LOG_INTERFACE, discards
            C.cast(data, C.POINTER(LogCallback))[0] = self._log
            return True
        if command == 16 and data:  # SET_VARIABLES, keep first/default value
            values = C.cast(data, C.POINTER(Variable))
            for index in range(1024):
                item = values[index]
                if not item.key:
                    missing = set(self.overrides) - set(self.options)
                    if missing:  # a renamed option would silently fall back (N64: to GL, absent here)
                        self.error = "core does not declare option " + b", ".join(sorted(missing)).decode()
                        return False
                    self.options.update(self.overrides)
                    return True
                if item.value and b"; " in item.value:
                    self.options[item.key] = item.value.split(b"; ", 1)[1].split(b"|", 1)[0]
            self.error = "too many core options"
            return False
        if command == 15 and data:  # GET_VARIABLE
            item = C.cast(data, C.POINTER(Variable)).contents
            item.value = self.options.get(item.key)
            return item.value is not None
        if command == 17 and data:  # GET_VARIABLE_UPDATE
            C.cast(data, C.POINTER(C.c_bool))[0] = False
            return True
        if command == 7:  # SHUTDOWN
            self.error = "core requested shutdown"
            return True
        self.unsupported.add(command)
        return False

    def _validate_video(self, width, height, pitch):
        row_size = width * (4 if self.pixel_format == 1 else 2)
        if not (0 < width <= 4096 and 0 < height <= 4096 and row_size <= pitch <= 32768):
            self.error = "invalid video geometry"
            return 0
        return row_size

    def _video(self, data, width, height, pitch):
        if not data:  # duplicate frame; retain previous digest
            return
        row_size = self._validate_video(width, height, pitch)
        if not row_size:
            return
        # Exclude pitch padding, which may be uninitialized/non-deterministic.
        checksum = hashlib.sha256()
        checksum.update(f"{width}:{height}:{self.pixel_format}:".encode())
        if pitch == row_size:
            checksum.update((C.c_ubyte * (height * row_size)).from_address(data))
        else:
            buf = memoryview((C.c_ubyte * ((height - 1) * pitch + row_size)).from_address(data))
            for row in range(height):
                start = row * pitch
                checksum.update(buf[start:start + row_size])
        self.frame_hash = checksum.hexdigest()
        self.video_frames += 1

    def _audio(self, left, right):
        self.audio_samples += 1

    def _audio_batch(self, data, frames):
        self.audio_samples += frames
        return frames

    def _input(self, port, device, index, button):
        if port < 2 and device == 1 and index == 0 and button < 16:
            return int(bool(self.buttons[port] & (1 << button)))
        if port < 2 and device == 5 and index < 2 and button < 2:  # ANALOG left/right, x/y
            return self.axes[port][index * 2 + button]
        return 0

    def step(self, p1=0, p2=0, axes=None):
        if not self.loaded:
            raise RuntimeError("core is closed")
        if any(type(mask) is not int or not 0 <= mask <= 0xFFFF for mask in (p1, p2)):
            raise ValueError("invalid controller mask")
        axes = axes or ((0, 0, 0, 0), (0, 0, 0, 0))
        if len(axes) != 2 or any(len(a) != 4 or any(type(v) is not int or not -32767 <= v <= 32767 for v in a)
                                 for a in axes):
            raise ValueError("invalid analog axes")
        self.buttons = (p1, p2); self.axes = tuple(tuple(a) for a in axes)
        self.lib.retro_run(); self.frames_run += 1
        if self.error:
            raise RuntimeError(self.error)
        return self.frame_hash

    def _warm(self):
        if self.warm_restore and not self.frames_run:
            self.step()  # Mupen64Plus-Next starts its emulation thread on the first frame

    def snapshot(self):
        if not self.loaded:
            raise RuntimeError("core is closed")
        self._warm()  # live 2026-11-17: N64 serialize also fails before the first frame
        size = self.lib.retro_serialize_size()
        if not 0 < size <= 64 * 1024 * 1024:
            raise ValueError("unsupported save-state size")
        state = C.create_string_buffer(size)
        if not self.lib.retro_serialize(state, size):
            raise RuntimeError("serialization failed")
        return state.raw

    def restore(self, state):
        if not self.loaded:
            raise RuntimeError("core is closed")
        if len(state) != self.lib.retro_serialize_size():
            raise ValueError("incompatible save-state size")
        self._warm()
        buffer = C.create_string_buffer(state)
        if not self.lib.retro_unserialize(buffer, len(state)):
            raise RuntimeError("restore failed")
        self.buttons = (0, 0); self.axes = ((0, 0, 0, 0), (0, 0, 0, 0))
        self.frame_hash = None

    def _save_ram(self):
        data, size = getattr(self.lib, "retro_get_memory_data", None), getattr(self.lib, "retro_get_memory_size", None)
        if data is None or size is None:
            return None
        data.restype, data.argtypes = C.c_void_p, [C.c_uint]
        size.restype, size.argtypes = C.c_size_t, [C.c_uint]
        size, address = size(0), data(0)  # RETRO_MEMORY_SAVE_RAM (cartridge battery)
        if not (address and 0 < size <= 4 * 1024 * 1024):
            return None
        return (C.c_uint8 * size).from_address(address)

    def save_ram(self):
        """A copy of the cartridge save memory, or None when the core exposes none."""
        if not self.loaded:
            raise RuntimeError("core is closed")
        memory = self._save_ram()
        return None if memory is None else bytes(memory)

    def load_save_ram(self, data):
        """Write cartridge save memory before the game reads it (after load, before play)."""
        memory = self._save_ram() if self.loaded else None
        if memory is None or len(data) != len(memory):
            raise ValueError("incompatible save memory")
        C.memmove(C.addressof(memory), bytes(data), len(data))

    def close(self):
        if self.loaded:
            self.lib.retro_unload_game()
            self.loaded = False
        if self.initialized:
            self.lib.retro_deinit()
            self.initialized = False
