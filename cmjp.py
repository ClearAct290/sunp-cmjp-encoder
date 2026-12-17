# Copyright (C) 2027 clearact290
# SPDX-License-Identifier: GPL-3.0-or-later
"""CMJP: camera-style MJPEG + PCM AVI writer. Needs only Pillow.

Feed it frames from any decoder and PCM from any source:

    with CMJPWriter("SUNP0001.AVI") as w:
        w.write_audio(pcm, rate=44100, channels=2, fmt="s16le")
        w.write_frame(rgb_bytes, pixfmt="RGB")
"""
from __future__ import annotations

import io
import math
import struct
import sys
from array import array
from collections import deque
from fractions import Fraction
from pathlib import Path

from PIL import Image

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


def camera_jpeg(img: Image.Image, q: int, index: int) -> bytes:
    """Encode one frame: SOI, APP0(14), DQT(3 tables), SOF0, SOS, scan, EOI."""
    sampling = 1 if index < 2 else 2                  # 4:2:2 first two, then 4:2:0
    bio = io.BytesIO()
    img.save(bio, "JPEG", quality=q, subsampling=sampling, optimize=False,
             progressive=False)
    qy, qc, scan = _split_jpeg(bio.getvalue())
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

    def encode(self, img: Image.Image, index: int) -> bytes:
        lo, hi = self.bounds()
        tried: dict[int, bytes] = {}

        def size_at(p):
            if p not in tried:
                tried[p] = camera_jpeg(img, self.q_list[p], index)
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
# Public API
# ==========================================================================
_PCM = {"s16le": ("h", 2, False, 1), "s16be": ("h", 2, True, 1), "u8": ("B", 1, False, 256),
        "s24le": (None, 3, False, 1 / 256), "s32le": ("i", 4, False, 1 / 65536),
        "f32le": ("f", 4, False, 32767)}


class PCMConverter:
    """Streaming conversion of interleaved PCM to 11025 Hz mono s16le."""

    def __init__(self, rate=ARATE, channels=1, fmt="s16le"):
        if fmt not in _PCM or rate <= 0 or channels < 1:
            raise ValueError(f"unsupported PCM: {fmt}, {rate} Hz, {channels} ch")
        self.spec = (rate, channels, fmt)
        self.step, self.pos = rate / ARATE, 0.0
        self.rest, self.buf = b"", []

    def feed(self, data) -> bytes:
        rate, ch, fmt = self.spec
        code, width, big, scale = _PCM[fmt]
        data = self.rest + bytes(data)
        cut = len(data) - len(data) % (width * ch)
        data, self.rest = data[:cut], data[cut:]
        if self.spec == (ARATE, 1, "s16le"):
            return data
        if code:
            a = array(code, data)
            if big != (sys.byteorder == "big"):
                a.byteswap()
        else:
            a = [int.from_bytes(data[i:i + 3], "little", signed=True)
                 for i in range(0, len(data), 3)]
        bias = 128 if fmt == "u8" else 0
        self.buf += [(sum(a[i:i + ch]) / ch - bias) * scale for i in range(0, len(a), ch)]
        out, p, step = array("h"), self.pos, self.step
        while p + max(step, 1) < len(self.buf):
            i = int(p)
            if step > 1:                      # downsampling: average the span
                seg = self.buf[i:int(p + step)]
                v = sum(seg) / len(seg)
            else:                             # upsampling: interpolate
                v = self.buf[i] + (self.buf[i + 1] - self.buf[i]) * (p - i)
            out.append(max(-32768, min(32767, round(v))))
            p += step
        del self.buf[:int(p)]
        self.pos = p - int(p)
        if sys.byteorder == "big":
            out.byteswap()
        return out.tobytes()


class CMJPWriter:
    """Write a camera AVI from pushed frames and PCM.

    src_fps: rate of the frames you push (None = already 30.194 fps).
    Push audio before, or alongside, the matching frames so it interleaves.
    """

    def __init__(self, path, width=640, height=480, *, src_fps=None, rate_control=None):
        self.path, self.size = Path(path), (width, height)
        self.src_fps = src_fps
        self.rc = rate_control or RateControl(DEFAULT_LO_KBPS, DEFAULT_HI_KBPS, False,
                                              EXTRA_LOW_Q + CAMERA_Q, True)
        self.avi = CameraAVI(self.path, width, height)
        self.pcm, self.conv = bytearray(), None
        self.chunks = self.pushed = 0

    def write_audio(self, data, rate=ARATE, channels=1, fmt="s16le"):
        if self.conv is None:
            self.conv = PCMConverter(rate, channels, fmt)
        elif self.conv.spec != (rate, channels, fmt):
            raise ValueError("PCM format changed mid-stream")
        self.pcm += self.conv.feed(data)
        self._interleave()

    def write_frame(self, frame, pixfmt="RGB"):
        """frame: a PIL image, or packed bytes/buffer (RGB, BGR, RGBA, BGRA, L)."""
        if isinstance(frame, Image.Image):
            img = frame.convert("RGB")
            if img.size != self.size:
                img = img.resize(self.size)
        else:
            mode = "L" if pixfmt == "L" else "RGB"
            img = Image.frombuffer(mode, self.size, frame, "raw", pixfmt, 0, 1).convert("RGB")
        self.pushed += 1
        due = (round(self.pushed * float(FPS) / self.src_fps) if self.src_fps
               else self.avi.frames + 1)
        while self.avi.frames < due:
            self.avi.add_video(self.rc.encode(img, self.avi.frames))
            self._interleave()

    def _audio_chunk(self):
        data = bytes(self.pcm[:ACHUNK])
        del self.pcm[:ACHUNK]
        self.avi.add_audio(data + bytes(ACHUNK - len(data)))
        self.chunks += 1

    def _interleave(self):
        while (len(self.pcm) >= ACHUNK and
               self.avi.frames >= round((self.chunks + 1) * ASAMPLES * float(FPS) / ARATE)):
            self._audio_chunk()

    def close(self):
        if not self.avi.frames:
            self.abort()
            raise ValueError("no frames were written")
        want = max(1, round(self.avi.frames / float(FPS) * ARATE / ASAMPLES))
        while self.chunks < want:
            self._audio_chunk()
        self.avi.close()

    def abort(self):
        self.avi.abort()
        self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.abort() if exc_type else self.close()
