"""Use ffmpeg as the decoder: python examples/ffmpeg_to_cmjp.py in.mp4 SUNP0001.AVI"""
import subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmjp import CMJPWriter

src, out = sys.argv[1:3]
ff = ["ffmpeg", "-v", "error", "-i", src]
with tempfile.TemporaryDirectory() as tmp, CMJPWriter(out) as w:
    pcm = Path(tmp, "a.pcm")
    subprocess.run(ff + ["-vn", "-ac", "1", "-ar", "11025", "-f", "s16le", str(pcm)])
    if pcm.exists():
        w.write_audio(pcm.read_bytes())
    vf = ("scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:-1:-1,"
          "fps=387000/12817")
    with subprocess.Popen(ff + ["-an", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                          stdout=subprocess.PIPE) as proc:
        while len(frame := proc.stdout.read(640 * 480 * 3)) == 640 * 480 * 3:
            w.write_frame(frame)
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
