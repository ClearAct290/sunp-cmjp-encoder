#!/usr/bin/env python3
"""
SUNP AVI Encoder (PyQt6)
========================

Writes AVI files laid out like the recordings of a Generalplus-based camera
(measured from its own SUNP0001.AVI). ffmpeg is only used to DECODE your
input; the AVI container and the JPEG headers are written here, byte for byte
in the camera's layout.

  Speed : NVIDIA GPU decoding (NVDEC) with on-GPU downscaling when available,
          JPEG encoding on several CPU threads, audio decoded alongside video.
          (NVENC is not used: it cannot write MJPEG.)

  Video : MJPG 640x480, 30.194 fps (387000/12817), baseline JPEG without
          Huffman tables, 4:2:0 (first two frames 4:2:2, as the camera does)
  Audio : LOCKED - PCM 16-bit, 11025 Hz, mono, 2048-byte chunks
  Rate  : default VBR, every ~1 s of video stays within 8000-8999 kbps
  Names : SUNP0001.AVI ... SUNP9999.AVI

Requires:  pip install PyQt6 Pillow      plus ffmpeg and ffprobe
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

# ==========================================================================
# Camera format constants (all measured from the camera's own file)
# ==========================================================================
FPS = Fraction(387000, 12817)          # measured capture rate
ARATE = 11025
ASAMPLES = 1024                        # samples per audio chunk
ACHUNK = ASAMPLES * 2                  # 2048 bytes
AUDIO_KBPS = ARATE * 16 / 1000

CHUNK_START = 32768                    # first movi chunk
MOVI_FOURCC = CHUNK_START - 4          # idx1 offsets are relative to this
HDR_IDX_OFFSET = 504                   # copy of idx1 inside the header JUNK

# private metadata block at the start of the header JUNK (184 bytes)
META = bytearray(184)
META[:92] = bytes.fromhex(
    "0d020000000000000000000088180000540000002300000000000000000000004344eb02"
    "e0018002e0018002e00111884baf765764000000".ljust(184, "0"))

# third quantisation table (id 2): constant in every camera frame, unused by SOF
DQT2 = bytes.fromhex("0217181824212447262647996656669999" + "99" * 48)

TS_FIRST = 0x0086BDC6                  # APP0 frame clock
TS_PER_FRAME = 3316.5

CAMERA_Q = (35, 43, 57, 72, 84)        # quality steps seen in the camera file
EXTRA_LOW_Q = (2, 5, 10, 20)           # only used if even q35 is too big
DEFAULT_LO_KBPS, DEFAULT_HI_KBPS = 8020, 8979   # inside 8000-8999
MAX_NUMBER = 9999
FAT32_LIMIT = 4_200_000_000
RESOLUTIONS = [((640, 480), "640 x 480 (camera)"), ((320, 240), "320 x 240")]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def name_for(n: int) -> str:
    return f"SUNP{n:04d}.AVI"


# ==========================================================================
# JPEG frame in the camera's header layout
# ==========================================================================
def _split_jpeg(jpg: bytes):
    """Return (luma table, chroma table, scan data incl. EOI) from a PIL JPEG."""
    i, tables = 2, {}
    while True:
        marker = jpg[i + 1]
        length = struct.unpack_from(">H", jpg, i + 2)[0]
        if marker == 0xDB:
            p = i + 4
            while p < i + 2 + length:
                tables[jpg[p] & 15] = jpg[p + 1:p + 65]
                p += 65
        i += 2 + length
        if marker == 0xDA:
            return tables[0], tables[1], jpg[i:]


def jpeg_parts(img: Image.Image, q: int, sampling: int):
    """The slow part of a frame. Pillow releases the GIL here, so it threads well."""
    bio = io.BytesIO()
    img.save(bio, "JPEG", quality=q, subsampling=sampling, optimize=False,
             progressive=False)
    return _split_jpeg(bio.getvalue())


def camera_jpeg(img: Image.Image, q: int, index: int, cache: dict) -> bytes:
    """Encode one frame: SOI, APP0(14), DQT(3 tables), SOF0, SOS, scan, EOI."""
    sampling = 1 if index < 2 else 2                  # 4:2:2 first two, then 4:2:0
    if (q, sampling) not in cache:
        cache[q, sampling] = jpeg_parts(img, q, sampling)
    qy, qc, scan = cache[q, sampling]
    w, h = img.size
    ts = (TS_FIRST + round(index * TS_PER_FRAME)) & 0xFFFFFFFF
    app0 = struct.pack(">IHHBBI", ts, 1, 0, q, index % 3, 0x3645)
    return b"".join((
        b"\xff\xd8",
        b"\xff\xe0\x00\x10", app0,
        b"\xff\xdb\x00\xc5", b"\x00", qy, b"\x01", qc, DQT2,
        b"\xff\xc0\x00\x11\x08", struct.pack(">HH", h, w), b"\x03",
        b"\x01", b"\x21" if sampling == 1 else b"\x22", b"\x00",
        b"\x02\x11\x01", b"\x03\x11\x01",
        b"\xff\xda\x00\x0c\x03\x01\x00\x02\x11\x03\x11\x00\x3f\x00",
        scan,
    ))


def pad4(n: int) -> int:
    return (n + 3) & ~3


# ==========================================================================
# Rate control
# ==========================================================================
class RateControl:
    """
    VBR: any run of 30 consecutive frames (about 1 s) averages lo..hi kbps, so
         the whole file does too. Frames that are too small even at the highest
         quality are zero-padded after the JPEG end marker.
    CBR: every frame has the same byte size.
    """
    WINDOW = 30

    def __init__(self, lo_kbps, hi_kbps, cbr, q_list, pad=True):
        fps = float(FPS)
        self.lo = lo_kbps * 1000 / 8 / fps            # bytes per frame
        self.hi = hi_kbps * 1000 / 8 / fps
        self.cbr, self.pad = cbr, pad
        self.q_list = sorted(q_list)
        self.pos = len(self.q_list) - 1
        self.sizes: deque[int] = deque(maxlen=self.WINDOW - 1)
        self.over = 0                                 # frames that could not fit

    def bounds(self):
        if self.cbr:
            size = pad4(round(self.lo))
            return size, size
        n = len(self.sizes) + 1
        s = sum(self.sizes)
        lo = max(self.lo * n - s, 0.75 * self.lo)
        hi = min(self.hi * n - s, 1.3 * self.hi)
        lo4 = pad4(math.ceil(lo))
        hi4 = int(hi) & ~3
        return lo4, max(lo4, hi4)

    def guess(self) -> list:
        """Qualities the next frames will most likely need (encoded ahead)."""
        return self.q_list[self.pos:self.pos + 2]

    def encode(self, img: Image.Image, index: int, cache: dict) -> bytes:
        lo, hi = self.bounds()
        tried: dict[int, bytes] = {}

        def size_at(p):
            if p not in tried:
                tried[p] = camera_jpeg(img, self.q_list[p], index, cache)
            return pad4(len(tried[p]))

        # highest quality that fits under hi, searching outward from last frame
        p, top = self.pos, len(self.q_list) - 1
        if size_at(p) <= hi:
            good, bad, step = p, None, 1
            while good < top:
                t = min(top, good + step)
                if size_at(t) <= hi:
                    good, step = t, step * 2
                else:
                    bad = t
                    break
        else:
            good, bad, step = None, p, 1
            while bad > 0:
                t = max(0, bad - step)
                if size_at(t) <= hi:
                    good = t
                    break
                bad, step = t, step * 2
        if good is not None and bad is not None:
            while bad - good > 1:
                mid = (good + bad) // 2
                if size_at(mid) <= hi:
                    good = mid
                else:
                    bad = mid
        if good is None:
            good = 0
            self.over += 1
        self.pos = good
        data = tried[good]
        size = pad4(len(data))
        if self.pad and size < lo:
            size = lo
        self.sizes.append(size)
        return data + bytes(size - len(data))


# ==========================================================================
# AVI writer in the camera's layout
# ==========================================================================
class CameraAVI:
    def __init__(self, path: Path, width=640, height=480):
        self.f = open(path, "w+b")
        self.f.write(bytes(CHUNK_START))
        self.w, self.h = width, height
        self.index: list[tuple[bytes, int, int, int]] = []
        self.frames = 0
        self.samples = 0
        self.video_bytes = 0
        self.q_first = self.q_last = None

    def _chunk(self, cid: bytes, data: bytes, flags: int):
        off = self.f.tell()
        self.f.write(cid + struct.pack("<I", len(data)) + data + bytes(len(data) & 1))
        self.index.append((cid, flags, off - MOVI_FOURCC, len(data)))

    def add_video(self, data: bytes):
        q = data[14]                                  # quality byte in APP0
        self.q_first = q if self.q_first is None else self.q_first
        self.q_last = q
        self._chunk(b"00dc", data, 0x10)
        self.frames += 1
        self.video_bytes += len(data)

    def add_audio(self, data: bytes):
        self._chunk(b"01wb", data, 0)
        self.samples += len(data) // 2

    def repeat_video(self):
        """Index the previous frame again (how the camera marks a dropped one)."""
        self.index.append(next(e for e in reversed(self.index) if e[0] == b"00dc"))
        self.frames += 1

    def size_now(self) -> int:
        return self.f.tell() + 32 * len(self.index) + 100_000

    def _shift(self, by: int):
        """Move all chunks toward the end of the file, last block first."""
        pos = self.f.tell()
        end = pos + by
        while by and pos > CHUNK_START:
            n = min(1 << 20, pos - CHUNK_START)
            pos -= n
            self.f.seek(pos)
            block = self.f.read(n)
            self.f.seek(pos + by)
            self.f.write(block)
        self.f.seek(end)

    def close(self):
        f = self.f
        idx = b"".join(struct.pack("<4sIII", *e) for e in self.index)
        # The header holds a full copy of the index, so long recordings get a
        # bigger header (whole 32 KB blocks). Index offsets are relative, so stay valid.
        start = -(-(HDR_IDX_OFFSET + 8 + len(idx) + 12) // 32768) * 32768
        self._shift(start - CHUNK_START)
        junk_at = f.tell()
        boundary = -(-(junk_at + 8) // 32768) * 32768
        junk_len = boundary + 504 - (junk_at + 8)
        file_len = boundary + 512 + len(idx)

        hdr = bytearray(start)
        # the camera stores per file: scale = sound length in ms, rate = frames * 1000
        ms = self.samples * 1000 // ARATE

        def put(off, data):
            hdr[off:off + len(data)] = data

        put(0, b"RIFF" + struct.pack("<I", file_len - 8) + b"AVI ")
        put(12, b"LIST" + struct.pack("<I", start - 32) + b"hdrl")
        put(24, b"avih" + struct.pack("<15I", 56, ms * 1000 // self.frames, 0, 0, 0x910,
                                      self.frames, 0, 2, 1048576, self.w, self.h,
                                      0, 0, 0, 0))
        put(88, b"LIST" + struct.pack("<I", 116) + b"strl")
        put(100, b"strh" + struct.pack("<I", 56) + b"vidsMJPG" +
            struct.pack("<10I4H", 0, 0, 0, ms, self.frames * 1000, 0, self.frames,
                        1048576, 0xFFFFFFFF, 0, 0, 0, self.w, self.h))
        put(164, b"strf" + struct.pack("<IIiiHH4sIiiII", 40, 40, self.w, self.h, 1, 24,
                                       b"MJPG", self.w * self.h * 3, 0, 0, 0, 0))
        put(212, b"LIST" + struct.pack("<I", 92) + b"strl")
        put(224, b"strh" + struct.pack("<I", 56) + b"auds" +
            struct.pack("<11I8x", 0, 0, 0, 0, 1000, ARATE * 1000, 0, self.samples,
                        10240, 0xFFFFFFFF, 2))
        put(288, b"strf" + struct.pack("<IHHIIHH", 16, 1, 1, ARATE, ARATE * 2, 2, 16))
        put(312, b"JUNK" + struct.pack("<I", start - 332))
        meta = bytearray(META)
        struct.pack_into("<I", meta, 0, len(self.index))
        struct.pack_into("<II", meta, 16, self.q_last or 84, self.q_first or 35)
        put(320, meta)
        put(HDR_IDX_OFFSET, b"idx1" + struct.pack("<I", len(idx)) + idx)
        put(start - 12, b"LIST" + struct.pack("<I", boundary + 504 - (start - 4)) + b"movi")
        assert len(hdr) == start

        junk = bytearray(junk_len)
        junk[-504:-504 + 373] = hdr[:373]             # camera keeps a header copy here
        f.write(b"JUNK" + struct.pack("<I", junk_len) + junk)
        f.write(b"idx1" + struct.pack("<I", len(idx)) + idx)
        f.seek(0)
        f.write(hdr)
        f.close()

    def abort(self):
        self.f.close()


# ==========================================================================
# Probing / settings
# ==========================================================================
@dataclass
class SourceInfo:
    path: str
    desc: str
    duration: float
    has_audio: bool
    sar: float
    codec: str = ""
    width: int = 0
    height: int = 0
    rotated: bool = False


def find_tool(name: str, hint: str = "") -> str | None:
    if hint and Path(hint).is_file():
        return hint
    return shutil.which(name)


def probe(ffprobe: str, path: str) -> SourceInfo:
    j = json.loads(subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
        capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    dur = float(j["format"].get("duration") or v.get("duration") or 0)
    try:
        n, d = (v.get("sample_aspect_ratio") or "1:1").split(":")
        sar = int(n) / int(d) or 1.0
    except (ValueError, ZeroDivisionError):
        sar = 1.0
    br = float(j["format"].get("bit_rate") or 0) / 1000
    desc = (f'{v.get("codec_name")} {v.get("width")}x{v.get("height")}, {dur:.2f} s, '
            f'~{br:,.0f} kbps total | audio: '
            + (f'{a.get("codec_name")} {a.get("sample_rate")} Hz {a.get("channels")} ch'
               if a else "none (silence will be written)"))
    rotated = bool(v.get("tags", {}).get("rotate")) or any(
        d.get("rotation") for d in v.get("side_data_list", []))
    return SourceInfo(path, desc, dur, a is not None, sar, v.get("codec_name", ""),
                      int(v.get("width") or 0), int(v.get("height") or 0), rotated)


@dataclass
class Settings:
    testing: bool = False
    cbr: bool = False
    kbps: int = 8500
    size: tuple = (640, 480)
    pad: bool = True
    split_min: int = 30
    gpu: bool = True

    def rate_control(self) -> RateControl:
        if not self.testing:
            return RateControl(DEFAULT_LO_KBPS, DEFAULT_HI_KBPS, False,
                               EXTRA_LOW_Q + CAMERA_Q, True)
        q = range(1, 96)
        if self.cbr:
            return RateControl(self.kbps, self.kbps, True, q, self.pad)
        return RateControl(self.kbps * 0.93, self.kbps * 1.01, False, q, self.pad)

    @property
    def nominal_kbps(self) -> int:
        return self.kbps if self.testing else 8500

    @property
    def frame_size(self) -> tuple:
        return self.size if self.testing else (640, 480)

    @property
    def split_frames(self) -> int:
        return int(self.split_min * 60 * FPS) if self.split_min else 0


def est_frames(info: SourceInfo) -> int:
    return max(1, round(info.duration * float(FPS)))


def est_parts(info: SourceInfo, s: Settings) -> int:
    return math.ceil(est_frames(info) / s.split_frames) if s.split_frames else 1


def est_bytes(info: SourceInfo, s: Settings) -> int:
    return int((s.nominal_kbps + AUDIO_KBPS) * 125 * info.duration) + 66000 * est_parts(info, s)


# ==========================================================================
# Encoding one input into one or more camera files
# ==========================================================================
class Cancelled(Exception):
    pass


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            break
        buf += part
    return bytes(buf)


CUVID = {"h264": "h264_cuvid", "hevc": "hevc_cuvid", "av1": "av1_cuvid",
         "vp9": "vp9_cuvid", "vp8": "vp8_cuvid", "vc1": "vc1_cuvid",
         "mpeg2video": "mpeg2_cuvid", "mpeg4": "mpeg4_cuvid"}


def decode_plan(ffmpeg, info: SourceInfo, w: int, h: int, use_gpu: bool, log):
    """Return (ffmpeg input options, video filter chain)."""
    # picture size inside the output frame (same maths as ffmpeg's "decrease")
    sw, sh = int(info.width * info.sar), info.height
    known = sw > 0 and sh > 0 and not info.rotated
    fw = min(w, round(h * sw / sh)) if known else w
    fh = min(h, round(w * sh / sw)) if known else h
    big = known and info.width >= 2 * fw and info.height >= 2 * fh

    opts, resized = [], False
    decoder = CUVID.get(info.codec) if use_gpu else None
    if decoder:
        opts = ["-c:v:0", decoder]
        if big:
            # NVDEC shrinks to twice the final size; the CPU does the last 2:1
            opts += ["-resize", f"{(2 * fw) & ~1}x{(2 * fh) & ~1}"]
        test = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", *opts, "-i", info.path,
             "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
            capture_output=True, creationflags=NO_WINDOW)
        if test.returncode:
            log(f"  GPU decoding not available for this file, using the CPU "
                f"({(test.stderr.decode(errors='replace').strip().splitlines() or [''])[0][-200:]})")
            opts = []
        else:
            resized = big
            log(f"  decoding on the NVIDIA GPU ({decoder})")

    if resized:
        scale = f"scale={fw}:{fh}:flags=lanczos,setsar=1,"
    else:
        # "area" looks right for big reductions and is much cheaper than lanczos
        flags = "area" if big else "lanczos"
        scale = (f"scale=w='trunc(iw*{info.sar:.6f})':h=ih,setsar=1,"
                 f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags={flags},")
    vf = (scale + f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
          f"fps={FPS.numerator}/{FPS.denominator}:start_time=0:eof_action=pass")
    return opts, vf


def encode_input(ffmpeg, info: SourceInfo, s: Settings, outdir: Path, number: int,
                 log=print, progress=lambda pct: None, cancel=None, protected=()):
    """Encode `info`, starting at SUNP<number>. Returns the list of files made."""
    cancel = cancel or threading.Event()
    w, h = s.frame_size
    made: list[Path] = []
    proc = aproc = writer = part = pool = None
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sunp_") as tmp:
        pcm = Path(tmp) / "audio.raw"
        errlog = Path(tmp) / "ffmpeg.log"
        base = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
        pcm.write_bytes(b"")
        in_opts, vf = decode_plan(ffmpeg, info, w, h, s.gpu, log)
        total = est_frames(info)
        done = 0
        rc = s.rate_control()
        try:
            aerrlog = Path(tmp) / "ffmpeg_audio.log"
            with open(errlog, "wb") as err, open(aerrlog, "wb") as aerr, \
                    open(pcm, "rb") as audio:
                if info.has_audio:
                    # runs beside the video decode instead of before it
                    aproc = subprocess.Popen(
                        base + ["-y", "-i", info.path, "-map", "0:a:0", "-vn", "-sn",
                                "-af", "volume=16dB,aresample=async=1:first_pts=0",
                                "-ac", "1", "-ar", str(ARATE), "-flush_packets", "1",
                                "-f", "s16le", str(pcm)],
                        stderr=aerr, creationflags=NO_WINDOW)
                proc = subprocess.Popen(
                    base + in_opts + ["-i", info.path, "-map", "0:v:0", "-an", "-sn", "-vf", vf,
                            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                    stdout=subprocess.PIPE, stderr=err, creationflags=NO_WINDOW)

                def audio_chunk():
                    if aproc:
                        end = audio.tell() + ACHUNK
                        while aproc.poll() is None and os.fstat(audio.fileno()).st_size < end:
                            if cancel.is_set():
                                raise Cancelled
                            time.sleep(0.02)
                        if aproc.poll():
                            tail = aerrlog.read_text(errors="replace")[-500:]
                            raise RuntimeError("audio decode failed: " + tail)
                    data = audio.read(ACHUNK)
                    writer.add_audio(data + bytes(ACHUNK - len(data)))

                def finish():
                    nonlocal writer
                    # pad / trim audio to the video length (whole 1024-sample chunks)
                    want = max(1, round(writer.frames / float(FPS) * ARATE / ASAMPLES))
                    while writer.samples // ASAMPLES < want:
                        audio_chunk()
                    kbps = writer.video_bytes * 8 / (writer.frames / float(FPS)) / 1000
                    frames = writer.frames
                    writer.close()
                    writer = None
                    os.replace(part, made[-1])
                    log(f"  -> {made[-1].name}: {frames} frames, {w}x{h}, video "
                        f"{kbps:,.0f} kbps, {made[-1].stat().st_size / 1e6:,.1f} MB")

                workers = max(1, (os.cpu_count() or 2) - 1)
                pool = ThreadPoolExecutor(workers)

                def prepare(img, qualities):
                    return {(q, 2): jpeg_parts(img, q, 2) for q in qualities}

                def frames():
                    """Read ahead and encode on the pool, yielding frames in order."""
                    pending = deque()
                    prev = img = job = None
                    while True:
                        raw = _read_exact(proc.stdout, w * h * 3)
                        if len(raw) < w * h * 3:
                            break
                        # the fps conversion repeats frames: encode each picture once
                        if raw != prev:
                            prev = raw
                            img = Image.frombuffer("RGB", (w, h), raw, "raw", "RGB", 0, 1)
                            job = pool.submit(prepare, img, rc.guess())
                        pending.append((img, job))
                        if len(pending) > 2 * workers + 2:
                            yield pending.popleft()
                    yield from pending

                chunks = 0
                for img, job in frames():
                    if cancel.is_set():
                        raise Cancelled
                    if writer and ((s.split_frames and writer.frames >= s.split_frames)
                                   or writer.size_now() > FAT32_LIMIT):
                        finish()
                    if writer is None:
                        num = number + len(made)
                        if num > MAX_NUMBER:
                            raise RuntimeError("ran past SUNP9999")
                        out = outdir / name_for(num)
                        if os.path.realpath(out) in protected:
                            raise RuntimeError(f"will not overwrite {out.name}")
                        part = out.with_suffix(".part")
                        writer = CameraAVI(part, w, h)
                        made.append(out)
                        rc = s.rate_control()
                        chunks = 0
                        # keep the audio position aligned with this segment
                        audio.seek(round(done / float(FPS) * ARATE) * 2)
                    writer.add_video(rc.encode(img, writer.frames, job.result()))
                    done += 1
                    # camera interleave: one audio chunk every ~2.8 frames
                    while writer.frames >= round((chunks + 1) * ASAMPLES * float(FPS) / ARATE):
                        audio_chunk()
                        chunks += 1
                    if done % 15 == 0:
                        progress(min(99, done * 100 // total))

                code = proc.wait()
                if code != 0 or done == 0:
                    tail = errlog.read_text(errors="replace")[-600:]
                    raise RuntimeError(f"ffmpeg could not decode the video (code {code}) {tail}")
                finish()
                secs = time.monotonic() - started
                log(f"  {done} frames in {secs / 60:.1f} min ({done / secs:.0f} fps)")
                if rc.over:
                    log(f"  note: {rc.over} frame(s) stayed above the target even at the "
                        "lowest quality")
        except BaseException:
            if writer:
                writer.abort()
            if part and part.exists():
                part.unlink(missing_ok=True)
            raise
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
            for p in (proc, aproc):
                if p and p.poll() is None:
                    p.kill()
                    p.wait()
    progress(100)
    return made


# ==========================================================================
# GUI
# ==========================================================================
class Worker(QThread):
    log = pyqtSignal(str)
    file_progress = pyqtSignal(int)
    overall = pyqtSignal(int, int)
    finished_ok = pyqtSignal(bool, str)

    def __init__(self, ffmpeg, infos, settings, outdir, first, last):
        super().__init__()
        self.ffmpeg, self.infos, self.settings = ffmpeg, infos, settings
        self.outdir, self.first, self.last = Path(outdir), first, last
        self.cancel_event = threading.Event()

    def run(self):
        try:
            self.outdir.mkdir(parents=True, exist_ok=True)
            sources = {os.path.realpath(i.path) for i in self.infos}
            # never touch inputs, or existing files outside the confirmed range
            protected = sources | {os.path.realpath(x) for x in self.outdir.glob("SUNP????.AVI")
                                   if x.stem[4:].isdigit() and int(x.stem[4:]) > self.last}
            made: list[Path] = []
            number = self.first
            total = self.last - self.first + 1
            for n, info in enumerate(self.infos, 1):
                self.log.emit(f"[{n}/{len(self.infos)}] {Path(info.path).name} -> {name_for(number)}")
                self.file_progress.emit(0)
                new = encode_input(self.ffmpeg, info, self.settings, self.outdir, number,
                                   self.log.emit, self.file_progress.emit,
                                   self.cancel_event, protected)
                made += new
                number += len(new)
                self.overall.emit(min(len(made), total), max(total, len(made)))
            # fill the rest of the sequence by repeating the encoded files
            i = 0
            while number <= self.last:
                if self.cancel_event.is_set():
                    raise Cancelled
                out = self.outdir / name_for(number)
                if os.path.realpath(out) in sources:
                    raise RuntimeError(f"{out.name} would overwrite an input file")
                shutil.copyfile(made[i % len(made)], out)
                i += 1
                if i % 100 == 0 or number == self.last:
                    self.log.emit(f"  copied up to {out.name}")
                self.overall.emit(number - self.first + 1, total)
                number += 1
            self.finished_ok.emit(True, f"Done: {number - self.first} file(s), "
                                        f"{name_for(self.first)} - {name_for(number - 1)} in {self.outdir}")
        except Cancelled:
            self.finished_ok.emit(False, "Cancelled.")
        except Exception as e:                                   # noqa: BLE001
            self.finished_ok.emit(False, f"Error: {e}")


class PadSpinBox(QSpinBox):
    def textFromValue(self, value: int) -> str:
        return f"{value:04d}"

    def valueFromText(self, text: str) -> int:
        digits = "".join(c for c in text if c.isdigit())
        return int(digits) if digits else self.minimum()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SUNP AVI Encoder")
        self.resize(760, 920)
        self.setAcceptDrops(True)
        self.cfg = QSettings("SUNPEncoder", "SUNPEncoder")
        self.infos: dict[str, SourceInfo] = {}
        self.worker: Worker | None = None
        self.ffmpeg = find_tool("ffmpeg", self.cfg.value("ffmpeg", "", str))
        self.ffprobe = find_tool("ffprobe", self.cfg.value("ffprobe", "", str))
        self._build_ui()
        self._refresh()

    def _build_ui(self):
        root = QWidget()
        scroll = QScrollArea()                  # usable on short screens too
        scroll.setWidgetResizable(True)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)
        v = QVBoxLayout(root)

        row = QHBoxLayout()
        self.ff_label = QLabel()
        b = QPushButton("Locate ffmpeg...")
        b.clicked.connect(self._pick_ffmpeg)
        row.addWidget(self.ff_label, 1)
        row.addWidget(b)
        v.addLayout(row)

        g = QGroupBox("Input files (drag and drop supported)")
        gl = QVBoxLayout(g)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMinimumHeight(80)
        self.list.currentItemChanged.connect(lambda *_: self._refresh())
        gl.addWidget(self.list)
        r = QHBoxLayout()
        self.input_buttons = []
        for text, fn in (("Add files...", self._add_files),
                         ("Remove selected", self._remove), ("Clear", self._clear)):
            bt = QPushButton(text)
            bt.clicked.connect(fn)
            r.addWidget(bt)
            self.input_buttons.append(bt)
        r.addStretch(1)
        gl.addLayout(r)
        self.src_label = QLabel()
        self.src_label.setWordWrap(True)
        gl.addWidget(self.src_label)
        v.addWidget(g)

        g = QGroupBox("Video  -  AVI / MJPG, 30.194 fps, camera layout")
        f = QFormLayout(g)
        self.chk_test = QCheckBox("Testing mode (custom bitrate)")
        self.chk_test.toggled.connect(self._refresh)
        f.addRow(self.chk_test)
        self.chk_cbr = QCheckBox("CBR  (unchecked = VBR)")
        self.chk_cbr.toggled.connect(self._refresh)
        f.addRow(self.chk_cbr)
        self.spin_kbps = QSpinBox()
        self.spin_kbps.setRange(100, 30000)
        self.spin_kbps.setSingleStep(50)
        self.spin_kbps.setValue(8500)
        self.spin_kbps.setSuffix(" kbps")
        self.spin_kbps.valueChanged.connect(self._refresh)
        f.addRow("Video bitrate:", self.spin_kbps)
        self.cmb_res = QComboBox()
        for key, text in RESOLUTIONS:
            self.cmb_res.addItem(text, key)
        self.cmb_res.currentIndexChanged.connect(self._refresh)
        f.addRow("Resolution:", self.cmb_res)
        self.chk_pad = QCheckBox("Pad small frames so simple scenes still reach the bitrate")
        self.chk_pad.setChecked(True)
        self.chk_pad.toggled.connect(self._refresh)
        f.addRow(self.chk_pad)
        self.chk_gpu = QCheckBox("Decode on the NVIDIA GPU (NVDEC) when possible")
        self.chk_gpu.setChecked(self.cfg.value("gpu", True, bool))
        self.chk_gpu.toggled.connect(lambda on: self.cfg.setValue("gpu", on))
        f.addRow(self.chk_gpu)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(self.fontMetrics().lineSpacing() * 3 + 4)
        f.addRow(self.hint)
        v.addWidget(g)

        g = QGroupBox("Audio  (locked)")
        gl = QVBoxLayout(g)
        gl.addWidget(QLabel("PCM signed 16-bit little-endian  |  11,025 Hz  |  mono"))
        v.addWidget(g)

        g = QGroupBox("Output")
        f = QFormLayout(g)
        r = QHBoxLayout()
        self.ed_out = QLineEdit(self.cfg.value("outdir", str(Path.home() / "SUNP_out"), str))
        self.ed_out.textChanged.connect(self._refresh)
        self.btn_out = QPushButton("Browse...")
        self.btn_out.clicked.connect(self._pick_out)
        r.addWidget(self.ed_out, 1)
        r.addWidget(self.btn_out)
        f.addRow("Folder:", r)
        self.spin_first = PadSpinBox()
        self.spin_first.setRange(1, MAX_NUMBER)
        self.spin_first.setPrefix("SUNP")
        self.spin_first.valueChanged.connect(self._refresh)
        f.addRow("First file number:", self.spin_first)
        self.chk_split = QCheckBox("Split long videos every:")
        self.chk_split.setChecked(self.cfg.value("split_enabled", True, bool))
        self.chk_split.setToolTip(
            "When unchecked, the encoder will not split at a time interval. "
            "The 4.2 GB file-size safety limit still applies."
        )
        self.chk_split.toggled.connect(
            lambda on: (self.cfg.setValue("split_enabled", on), self._refresh())
        )
        self.spin_split = QSpinBox()
        self.spin_split.setRange(1, 120)
        self.spin_split.setValue(30)
        self.spin_split.setSuffix(" min")
        self.spin_split.setToolTip("Time interval used when timed splitting is enabled.")
        self.spin_split.valueChanged.connect(self._refresh)
        split_row = QHBoxLayout()
        split_row.addWidget(self.chk_split)
        split_row.addWidget(self.spin_split)
        split_row.addStretch(1)
        f.addRow(split_row)
        r = QHBoxLayout()
        self.chk_seq = QCheckBox("Generate a numbered sequence up to:")
        self.chk_seq.toggled.connect(self._refresh)
        self.spin_last = PadSpinBox()
        self.spin_last.setRange(1, MAX_NUMBER)
        self.spin_last.setPrefix("SUNP")
        self.spin_last.setValue(MAX_NUMBER)
        self.spin_last.valueChanged.connect(self._refresh)
        r.addWidget(self.chk_seq)
        r.addWidget(self.spin_last)
        r.addStretch(1)
        f.addRow(r)
        self.seq_label = QLabel()
        self.seq_label.setWordWrap(True)
        self.seq_label.setMinimumHeight(self.fontMetrics().lineSpacing() * 2 + 4)
        f.addRow(self.seq_label)
        v.addWidget(g)

        r = QHBoxLayout()
        self.btn_start = QPushButton("Encode")
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._cancel)
        r.addWidget(self.btn_start)
        r.addWidget(self.btn_cancel)
        v.addLayout(r)
        self.bar_file = QProgressBar()
        self.bar_file.setFormat("Current input  %p%")
        self.bar_all = QProgressBar()
        self.bar_all.setFormat("Overall  %v / %m files")
        v.addWidget(self.bar_file)
        v.addWidget(self.bar_all)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.logbox.setFont(mono)
        self.logbox.setMinimumHeight(100)
        v.addWidget(self.logbox, 1)

    # ---- helpers ----
    def _paths(self):
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def _settings(self) -> Settings:
        return Settings(self.chk_test.isChecked(), self.chk_cbr.isChecked(),
                        self.spin_kbps.value(), tuple(self.cmb_res.currentData()),
                        self.chk_pad.isChecked(),
                        self.spin_split.value() if self.chk_split.isChecked() else 0,
                        self.chk_gpu.isChecked())

    def _range(self, s: Settings):
        """first number, last number, estimated files from encoding, total files"""
        first = self.spin_first.value()
        parts = sum(est_parts(self.infos[p], s) for p in self._paths())
        need = first + max(parts, 1) - 1
        last = max(need, self.spin_last.value()) if self.chk_seq.isChecked() else need
        return first, last, parts, last - first + 1

    def _estimate(self, s: Settings, total: int) -> int:
        sizes = []
        for p in self._paths():
            n = est_parts(self.infos[p], s)
            sizes += [est_bytes(self.infos[p], s) // n] * n
        if not sizes:
            return 0
        whole, rest = divmod(total, len(sizes))
        return whole * sum(sizes) + sum(sizes[:rest])

    def _free_bytes(self) -> int:
        p = Path(self.ed_out.text() or ".").expanduser()
        while not p.exists() and p != p.parent:
            p = p.parent
        try:
            return shutil.disk_usage(p).free
        except OSError:
            return 0

    # ---- inputs ----
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        if not self.worker:
            self._add_paths([u.toLocalFile() for u in e.mimeData().urls()])

    def _add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select videos", self.cfg.value("indir", "", str),
            "Video (*.avi *.mp4 *.mov *.mkv *.webm);;All files (*)")
        if files:
            self.cfg.setValue("indir", str(Path(files[0]).parent))
            self._add_paths(files)

    def _add_paths(self, paths):
        if not self.ffprobe:
            QMessageBox.warning(self, "ffprobe missing", "Locate ffmpeg/ffprobe first.")
            return
        for p in paths:
            if not os.path.isfile(p) or p in self.infos:
                continue
            try:
                self.infos[p] = probe(self.ffprobe, p)
            except Exception as e:                               # noqa: BLE001
                self.logbox.appendPlainText(f"Could not read {p}: {e}")
                continue
            it = QListWidgetItem(Path(p).name)
            it.setData(Qt.ItemDataRole.UserRole, p)
            self.list.addItem(it)
        if self.list.count() and not self.list.currentItem():
            self.list.setCurrentRow(0)
        self._refresh()

    def _remove(self):
        for it in self.list.selectedItems():
            self.infos.pop(it.data(Qt.ItemDataRole.UserRole), None)
            self.list.takeItem(self.list.row(it))
        self._refresh()

    def _clear(self):
        self.list.clear()
        self.infos.clear()
        self._refresh()

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.ed_out.text())
        if d:
            self.ed_out.setText(d)

    def _pick_ffmpeg(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select the ffmpeg executable")
        if f:
            self.ffmpeg = f
            self.ffprobe = find_tool("ffprobe", str(Path(f).with_name("ffprobe" + Path(f).suffix)))
            self.cfg.setValue("ffmpeg", f)
            self.cfg.setValue("ffprobe", self.ffprobe or "")
            self._refresh()

    # ---- state ----
    def _refresh(self, *_):
        if not hasattr(self, "btn_start"):
            return
        busy = self.worker is not None
        testing = self.chk_test.isChecked()
        for wdg in (self.chk_cbr, self.spin_kbps, self.cmb_res, self.chk_pad):
            wdg.setEnabled(testing and not busy)
        for wdg in (self.chk_test, self.chk_seq, self.spin_first, self.chk_split,
                    self.ed_out, self.btn_out, self.list, self.chk_gpu, *self.input_buttons):
            wdg.setEnabled(not busy)
        self.spin_split.setEnabled(self.chk_split.isChecked() and not busy)
        self.spin_last.setEnabled(self.chk_seq.isChecked() and not busy)
        self.btn_cancel.setEnabled(busy)
        ok = bool(self.ffmpeg and self.ffprobe)
        self.btn_start.setEnabled(ok and not busy and self.list.count() > 0)
        self.ff_label.setText(f"ffmpeg: {self.ffmpeg}" if ok else
                              "<b style='color:#c0392b'>ffmpeg / ffprobe not found</b>")

        it = self.list.currentItem()
        info = self.infos.get(it.data(Qt.ItemDataRole.UserRole)) if it else None
        self.src_label.setText(info.desc if info else "No file loaded.")

        s = self._settings()
        gb_hr = (s.nominal_kbps + AUDIO_KBPS) * 125 * 3600 / 1e9
        lines = [f"~{gb_hr:.2f} GB per hour = about {64 / gb_hr:.0f} h on a 64 GB card."]
        if not testing:
            lines.insert(0, "Default: VBR, 8000-8999 kbps, 640 x 480, camera quality steps.")
        else:
            lines.append("Untested on the camera: other bitrates and sizes. Very low targets "
                         "may not be reachable.")
        self.hint.setText("<br>".join(lines))

        if info:
            first, last, parts, total = self._range(s)
            text = (f"{name_for(first)}" + (f" ... {name_for(min(last, MAX_NUMBER))}" if total > 1 else "")
                    + f"  ({total:,} file(s), ~{self._estimate(s, total) / 1e9:,.2f} GB; "
                      f"free: {self._free_bytes() / 1e9:,.1f} GB)")
            if total > parts:
                text += "  Encoded files are repeated to fill the numbers."
            self.seq_label.setText(text)
        else:
            self.seq_label.setText("")

    # ---- run ----
    def _start(self):
        s = self._settings()
        infos = [self.infos[p] for p in self._paths()]
        first, last, _, total = self._range(s)
        if last > MAX_NUMBER:
            QMessageBox.warning(self, "Too many files", "That would go past SUNP9999.")
            return
        outdir = Path(self.ed_out.text()).expanduser()
        need, free = self._estimate(s, total), self._free_bytes()
        if need > free:
            QMessageBox.critical(self, "Not enough space",
                                 f"Needs ~{need / 1e9:,.1f} GB, only {free / 1e9:,.1f} GB free.")
            return
        existing = [n for n in range(first, last + 1) if (outdir / name_for(n)).exists()]
        if existing or total >= 100:
            msg = (f"{len(existing):,} file(s) already exist (first: {name_for(existing[0])}). "
                   "Overwrite?" if existing else
                   f"Write {total:,} files (~{need / 1e9:,.1f} GB)?")
            if QMessageBox.question(self, "Please confirm", msg) != QMessageBox.StandardButton.Yes:
                return
        self.cfg.setValue("outdir", str(outdir))
        self.logbox.clear()
        self.bar_file.setValue(0)
        self.bar_all.setRange(0, total)
        self.bar_all.setValue(0)
        self.worker = Worker(self.ffmpeg, infos, s, outdir, first, last)
        self.worker.log.connect(self.logbox.appendPlainText)
        self.worker.file_progress.connect(self.bar_file.setValue)
        self.worker.overall.connect(self._overall)
        self.worker.finished_ok.connect(self._finished)
        self.worker.start()
        self._refresh()

    def _overall(self, done, total):
        self.bar_all.setRange(0, total)
        self.bar_all.setValue(done)

    def _cancel(self):
        if self.worker:
            self.worker.cancel_event.set()

    def _finished(self, ok, msg):
        self.logbox.appendPlainText(msg)
        self.worker.wait()
        self.worker = None
        self._refresh()
        if ok:
            QMessageBox.information(self, "Finished", msg)
        elif msg != "Cancelled.":
            QMessageBox.warning(self, "Stopped", msg)

    def closeEvent(self, e):
        if self.worker:
            self.worker.cancel_event.set()
            self.worker.wait(10000)
        e.accept()


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
