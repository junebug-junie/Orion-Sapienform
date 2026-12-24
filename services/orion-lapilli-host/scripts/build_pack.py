#!/usr/bin/env python3
"""Make the Tinfield-1 pack Lapilli serves: download the pinned sources, convert, verify.

  build_pack.py fetch     download into /build (resumes; each file is checked against its SHA-256)
  build_pack.py convert   write /models/Tinfield-1-Q4_K_XL.basalt and verify it (needs Lapilli's image)

Needs no GPU. Standard library only. Sources, sizes and hashes are Lapilli 255981e's own
serve/models_catalog.py entries. Nothing here deletes a source or a finished pack.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

BUILD = Path(os.environ.get("LAPILLI_BUILD_DIR", "/build"))
MODELS = Path(os.environ.get("LAPILLI_MODELS_DIR", "/models"))
CONVERT = Path("/opt/basalt/tools/convert/convert.py")
CONVERT_PYTHON = Path("/opt/basalt/.venv/bin/python")

TINFIELD = "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF", "ea53c4c66cff9efdd08c96423838d9a221cca53e"
FLASH_NEXT = "jesdga/Qwen3.8-Flash-Next-Basalt", "fc721830e519ab52012d372e89b90d9a7df30ff2"
BASE = "Qwen3.8-FN-UD-Q4_K_XL.basalt"
PACK = "Tinfield-1-Q4_K_XL.basalt"
PACK_SIZE = 115250943691
PACK_SHA256 = "58f46e18fd25a9a3346a00a79742311451897f6d935966802ac8c7c3f187da7c"

# (repo and revision, file, bytes, sha256)
SOURCES = [
    (TINFIELD, "tinfield-1-Q4_K_XL-00001-of-00006.gguf", 3364284800,
     "abc73634210c74e999526d5f37d192ebcebf4a9ac883eed501e1d14436a2f746"),
    (TINFIELD, "tinfield-1-Q4_K_XL-00002-of-00006.gguf", 28800138432,
     "01ea9ac70e5051ab255ad73c3fe270dbd955c01cfeb16b69e3def867fa4a2c0c"),
    (TINFIELD, "tinfield-1-Q4_K_XL-00003-of-00006.gguf", 24164555328,
     "f5559a6971719745a288c97a6536f64fb4f3661278faf0f17d5421acd07e43a6"),
    (TINFIELD, "tinfield-1-Q4_K_XL-00004-of-00006.gguf", 23988456000,
     "09d0976ed0086e8e89035adb1af9b553b2daad17d46f12007ddb039ecb2ad964"),
    (TINFIELD, "tinfield-1-Q4_K_XL-00005-of-00006.gguf", 24646974976,
     "60fe7a97c12fe1376c8e95d18626c1b68abb4f2fe3604c9f9f8517150ed32b75"),
    (TINFIELD, "tinfield-1-Q4_K_XL-00006-of-00006.gguf", 6314190752,
     "556986cee220d9dc0dc15acdba75710852e7a8f2d05621e3afc3eba28afe56cc"),
    (FLASH_NEXT, BASE, 115307561176,
     "1e33bd4837ec26f5771509e3f8e2ab911af4562264e6fb8e0993d6711da00c01"),
]
CHUNK = 8 << 20
ATTEMPTS = 30


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def check(path, size, digest):
    """Raise unless the file is exactly the pinned one."""
    actual = path.stat().st_size
    if actual != size:
        raise ValueError(f"{path.name}: {actual} bytes, expected {size}")
    found = sha256(path)
    if found != digest:
        raise ValueError(f"{path.name}: sha256 {found}, expected {digest}")


def stream(url, part, size):
    """Append to part from where it stops. The server must honour the range, or we start over."""
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        with open(part, "ab" if have and response.status == 206 else "wb") as out:
            next_note = time.monotonic() + 60
            while block := response.read(CHUNK):
                out.write(block)
                if time.monotonic() >= next_note:
                    log(f"{part.name}: {out.tell() / size:.0%}")
                    next_note = time.monotonic() + 60


def download(source, part):
    (repo, revision), name, size, _digest = source
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    for attempt in range(1, ATTEMPTS + 1):
        try:
            stream(url, part, size)
            if part.stat().st_size >= size:
                break
            log(f"{name}: connection closed early, resuming")
        except (OSError, urllib.error.URLError) as exc:
            log(f"{name}: attempt {attempt} failed: {exc}")
            time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"{name}: gave up after {ATTEMPTS} attempts; run fetch again to resume")


def fetch_one(source):
    _origin, name, size, digest = source
    done = BUILD / name
    if done.exists():
        check(done, size, digest)
        log(f"{name}: already here, sha256 ok")
        return
    part = BUILD / f"{name}.part"
    download(source, part)
    try:
        check(part, size, digest)
    except ValueError as exc:
        # A full-size file with wrong bytes can never be resumed into a right one: start it over, once.
        log(f"{exc}; downloading it again from the start")
        part.unlink()
        download(source, part)
        check(part, size, digest)
    part.rename(done)
    log(f"{name}: done, sha256 ok")


def fetch():
    BUILD.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch_one, SOURCES))
    log("all sources present and verified")


def convert_command(out):
    return [str(CONVERT_PYTHON), str(CONVERT), "--gguf", str(BUILD / SOURCES[0][1]),
            "--sections-from", str(BUILD / BASE), "--compat-bf16",
            "--name", "Tinfield-1 Q4_K_XL", "--out", str(out)]


def convert():
    pack = MODELS / PACK
    if not pack.exists():
        # The converter gets a name no server config uses, so a half-written pack is never served.
        building = MODELS / f"building-{PACK}"
        subprocess.run(convert_command(building) + ["--force"], check=True)
        subprocess.run([str(CONVERT_PYTHON), str(CONVERT), "--verify", str(building),
                        "--gguf", str(BUILD / SOURCES[0][1])], check=True)
        check(building, PACK_SIZE, PACK_SHA256)
        building.rename(pack)
    else:
        check(pack, PACK_SIZE, PACK_SHA256)
    log(f"{pack}: size and sha256 match Lapilli's published pack")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fetch", "convert"))
    {"fetch": fetch, "convert": convert}[parser.parse_args(argv).step]()


if __name__ == "__main__":
    sys.exit(main())
