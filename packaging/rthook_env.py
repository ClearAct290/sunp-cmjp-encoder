# Packaged Linux app: give system ffmpeg the normal library path, not the bundled one.
import os, sys
if sys.platform.startswith("linux"):
    old = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    os.environ.pop("LD_LIBRARY_PATH", None)
    if old:
        os.environ["LD_LIBRARY_PATH"] = old
