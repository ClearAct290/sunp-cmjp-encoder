# SUNP Encoder (CMJP)

<img src="assets/icon.png" width="128" alt="The camera">

Turns videos into AVI files that play on a small "Ourlife" camera.

**CMJP** ("Chinese MJPEG") is this project's name for the camera's layout. It is not a new codec:
it is MJPEG video and PCM audio in an AVI, arranged the way the camera writes it.
The layout resembles the AVI packer from Generalplus, a chip maker in Taiwan;
the camera's actual chip is unconfirmed.

| | |
|---|---|
| Video | MJPEG, 640x480, 30.194 fps, default 8000-8999 kbps |
| Audio | PCM 16-bit, 11025 Hz, mono |
| Names | `SUNP0001.AVI` to `SUNP9999.AVI` |

Short clips are confirmed on the camera. Long videos, 320x240 and other bitrates are less tested.

## Run the app
Install Python 3.10+ and [FFmpeg](https://ffmpeg.org) (`ffmpeg` and `ffprobe` on your PATH).

    pip install -r requirements.txt
    python sunp_encoder.py

## Build a one-file app
Windows: run `build.bat`. Linux: run `./build.sh`. The result is in `dist/`.
FFmpeg is not bundled. Linux program files can't carry an icon; the icon applies to the Windows exe.

## Use the codec in your project
Copy `cmjp.py` (needs only Pillow).

```python
from cmjp import CMJPWriter

with CMJPWriter("SUNP0001.AVI", src_fps=30) as w:
    w.write_audio(pcm_bytes, rate=44100, channels=2, fmt="s16le")
    for frame in my_decoder:          # 640x480 packed bytes, or PIL images
        w.write_frame(frame, pixfmt="BGR")
```

- PCM: `u8`, `s16le`, `s16be`, `s24le`, `s32le`, `f32le`, any rate and channel count.
  The built-in resampler is simple and slow on long tracks; feed 11025 Hz mono `s16le` when you can.
- Pixels: `RGB`, `BGR`, `RGBA`, `BGRA`, `L`, or PIL images.
- The library writes one file and does not split large ones (keep under 4 GB on FAT32).
- Full example: `examples/ffmpeg_to_cmjp.py`.

`sunp_encoder.py` keeps its own copy of the format code, so apply format fixes to both files.

## Disclaimer
Not affiliated with or endorsed by Ourlife or Generalplus.

## License
Copyright (C) 2027 clearact290.

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License, version 3 or (at your option) any later version. It comes with
ABSOLUTELY NO WARRANTY. See `LICENSE`.
