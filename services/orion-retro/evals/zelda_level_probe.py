"""Which dungeon is this? A live probe of the bytes behind Retro's ``dungeon`` field (app/zelda/observe.py).

Reads $10 (level), $16 (save slot) and $62D-$62F (each slot's quest: 0 first, 1 second) and writes the
picture of the same frame. The game prints "LEVEL-N" at the top of a dungeon screen, so a person can check
the number against something that is not the byte itself. No live session, and no RAM writes except in
the separate --load-every-level check.

  - saved states: every Zelda save under --saves (mount it read-only), restored and run for a second;
  - fresh games: walk into Level 1 in both quests, then through one door where one is open;
  - slot 2: a second-quest game registered in the second slot, to check the slot byte in play.

Run inside the retro image, like zelda_dojo.py:
  python services/orion-retro/evals/zelda_level_probe.py --core /opt/retro/core.so --catalog /catalog \
      --saves /saves --out /out
"""
import argparse
import ctypes as C
import json
from pathlib import Path
import random
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zelda_play  # noqa: E402
from zelda_dojo import Dojo, walk_to_level1  # noqa: E402
from orion.retro.probe import CoreProbe  # noqa: E402

ROMS = ('the-legend-of-zelda', 'the-legend-of-zelda-prg1')


class SeeingCore(CoreProbe):
    """CoreProbe that also keeps the last picture."""
    picture = None

    def _video(self, data, width, height, pitch):
        super()._video(data, width, height, pitch)
        if data:
            size = width * (4 if self.pixel_format == 1 else 2)
            self.picture = (width, height, b''.join(C.string_at(data + r * pitch, size) for r in range(height)))

    def write_ppm(self, path):
        w, h, raw = self.picture
        out = bytearray()
        if self.pixel_format == 1:                             # XRGB8888, little-endian
            for i in range(0, len(raw), 4): out += bytes((raw[i + 2], raw[i + 1], raw[i]))
        for i in range(0, len(raw) if self.pixel_format != 1 else 0, 2):
            v = raw[i] | raw[i + 1] << 8
            r, g, b = ((v >> 11 & 31, v >> 6 & 31, v & 31) if self.pixel_format == 2 else (v >> 10 & 31, v >> 5 & 31, v & 31))
            out += bytes((r << 3, g << 3, b << 3))
        path.write_bytes(b'P6 %d %d 255\n' % (w, h) + bytes(out))


zelda_play.CoreProbe = SeeingCore


class Probe(Dojo):
    def boot_slot(self, name, slot):
        """boot(), but the name goes in save slot 2 or 3 and that slot is started."""
        self.step(0, 120); self.press(zelda_play.START, 60)
        assert self.wait_mode(1, 300), 'file select'
        while self.ram(0x16) != 3 and self.frame < 1000: self.press(zelda_play.SEL, 10)
        self.press(zelda_play.START, 60)
        assert self.wait_mode(0x0E, 300), 'register'
        while self.ram(0x16) != slot - 1 and self.frame < 1500: self.press(zelda_play.SEL, 10)
        self.write_name(name)
        while self.ram(0x16) != 3 and self.frame < 3000: self.press(zelda_play.SEL, 10)
        self.press(zelda_play.START, 60)
        assert self.wait_mode(1, 300), 'back to file select'
        while self.ram(0x16) != slot - 1 and self.frame < 4000: self.press(zelda_play.SEL, 10)
        self.press(zelda_play.START, 10)
        assert self.wait_mode(5, 600), 'gameplay'
        self.step(0, 60)

    def note(self, out, name, **extra):
        row = dict(name=name, mode=self.obs.get('mode'), level_byte=self.ram(0x10), shown_byte=self.core.save_ram()[0xBB1], slot_byte=self.ram(0x16),
                   quests=[self.ram(0x62D + i) for i in range(3)], room=self.ram(0xEB),
                   level_field=self.obs.get('level'), dungeon_field=self.obs.get('dungeon'), **extra)
        self.core.write_ppm(out / f'{name}.ppm')
        print(json.dumps(row), flush=True)
        return row


def load_every_level(args, out):
    """OFFLINE ONLY, AND IT WRITES RAM, unlike the rest: ask the game to load each dungeon by number, then let it
    draw. The screen's "LEVEL-N" and the room it starts in come from the game, not from this script."""
    rows = []
    for slot, quest, name in ((1, 1, 'A'), (2, 2, 'ZELDA'), (3, 1, 'A'), (3, 2, 'ZELDA')):
        h = new(args, ROMS[1], f'load-q{quest}')
        h.boot(name) if slot == 1 else h.boot_slot(name, slot)
        start = h.core.snapshot()
        for level in range(1, 10):
            h.core.restore(start); h.step(0, 2)
            ram = (C.c_uint8 * 2048).from_address(h.core.lib.retro_get_memory_data(2))
            ram[0x10] = level; ram[0x11] = 0; ram[0x13] = 0; ram[0x12] = 2      # mode 2: load this level
            reached = h.wait_mode(5, 1500); h.step(0, 30)
            rows.append(h.note(out, f'load-slot{slot}-q{quest}-level{level}', reached_play=reached))
    return rows


def new(args, rom, tag):
    return Probe(args.core, Path(args.catalog) / f'{rom}.nes', Path(tempfile.mkdtemp(prefix='zelda-level-')), tag)


def main(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.load_every_level:
        (out / 'load_rows.json').write_text(json.dumps(load_every_level(args, out), indent=1)); return
    rows = []
    for rom in ROMS if args.saves else ():
        h = new(args, rom, 'saves')
        for meta in sorted((Path(args.saves) / rom).glob('*.json')):
            m = json.loads(meta.read_text())
            if m['core_sha256'] != h.core.identity['core_sha256']: continue
            h.step(); h.core.restore(meta.with_suffix('.state').read_bytes()); h.step(0, 60)
            rows.append(h.note(out, f'save-{meta.stem[:8]}', saved=m['created_utc']))
    h = new(args, ROMS[1], 'slot2'); h.boot_slot('ZELDA', 2); rows.append(h.note(out, 'slot2-second-quest'))
    for quest, name in ((1, 'A'), (2, 'ZELDA')):
        rng = random.Random(args.seed); Dojo.rng = random.Random(args.seed + 1)
        h = new(args, ROMS[1], f'q{quest}'); h.boot(name); h.hand_off()
        for goal in ({'kind': 'enter', 'tile': {'x': 8, 'y': 2}}, {'kind': 'collect', 'tile': {'x': 15, 'y': 12}},
                     {'kind': 'exit', 'dir': 'S'}): h.goal(goal, {'kind': 'unknown'}, 20)
        rows.append(h.note(out, f'q{quest}-overworld'))
        walk_to_level1(h, rng); rows.append(h.note(out, f'q{quest}-level1'))
        inside = h.core.snapshot(); first = h.ram(0xEB)
        for d in 'EWN' * 4:                                    # any open door: the number must hold in the next room
            _, _, after = h.try_goal(inside, {'kind': 'exit', 'dir': d})
            if after is not None and h.obs.get('mode') == 'play' and h.ram(0xEB) != first and h.ram(0x10):
                h.step(0, 30); rows.append(h.note(out, f'q{quest}-level1-next', door=d)); break
        for _ in range(12):
            _, _, after = h.try_goal(inside, {'kind': 'exit', 'dir': 'S'})
            if after is not None and h.obs.get('level') == 0 and h.obs.get('mode') == 'play':
                h.step(0, 30); rows.append(h.note(out, f'q{quest}-back-outside')); break
    (out / 'rows.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--core', required=True); p.add_argument('--catalog', required=True)
    p.add_argument('--saves', help='read-only copy or mount of the save root'); p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--load-every-level', action='store_true', help='offline check of levels 1-9 in both quests; writes RAM')
    main(p.parse_args())
