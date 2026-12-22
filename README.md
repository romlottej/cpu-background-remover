# cpu-background-remover

Cuts the person out of a video. No green screen, no graphics card, no upload: it runs on the processor of your own computer.

    $ ./bgremove.py talk.mp4
    120/120 frames, 2.8 per second, 0.0 min left
    120 frames in 0.7 min: talk_alpha.mov

## What you get

| Command | Result |
|---|---|
| `./bgremove.py talk.mp4` | transparent video (ProRes 4444 `.mov`) for Premiere, Resolve or After Effects |
| `--mode green` | the person on pure green |
| `--mode color --bg "#1E90FF"` | the person on a colour |
| `--mode image --bg room.jpg` | the person in front of a picture |

The sound is kept. An existing file is never overwritten.

## Install

You need [ffmpeg](https://ffmpeg.org) and [uv](https://docs.astral.sh/uv/). Then:

    chmod +x bgremove.py
    ./bgremove.py talk.mp4 --duration 3

uv fetches the two Python packages by itself. Without uv: `pip install numpy onnxruntime`, then `python bgremove.py talk.mp4`.

The first run downloads the model (15 MB) and checks that it is the right file.

## Good to know

- **It is slow.** An old laptop (Ryzen 5 3500U) does about 3 frames per second at 1280x720, so 10 seconds of video take under 2 minutes. Try `--duration 3` first.
- **It is made for people.** Things they hold mostly stay, animals and products do not work well.
- `--model fine` gives finer edges, is much slower and downloads 107 MB.
- Transparent files are big: 5 seconds at 1280x720 are about 150 MB.
- Very fast movement and hair in front of a busy background can leave a soft edge.

Tested on Linux.

## Licences

This script is MIT. The model is [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) by Shanchuan Lin and others. It is not part of this repo: the script downloads it from their release page, and it has its own licence, GPL-3.0.

Tests: `uv run --with pytest --with numpy --with onnxruntime pytest`

Idea and testing: Bence Gregus. The code was written with Claude Code. MIT licence.
