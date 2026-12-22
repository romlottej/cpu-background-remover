#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "onnxruntime"]
# ///
"""Remove the background behind a person in a video. Runs on the processor, no graphics card needed.

  bgremove.py talk.mp4                             transparent ProRes 4444 .mov
  bgremove.py talk.mp4 --mode green                person on pure green, .mp4
  bgremove.py talk.mp4 --mode color --bg "#1E90FF" person on a colour, .mp4
  bgremove.py talk.mp4 --mode image --bg room.jpg  person in front of a picture, .mp4

The sound is kept. The model (Robust Video Matting) is downloaded once, on the first run.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

RELEASE = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/"
MODELS = {  # name: (file, sha256)
    "fast": ("rvm_mobilenetv3_fp32.onnx", "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"),
    "fine": ("rvm_resnet50_fp32.onnx", "25db300fcb6ee27f941a1b52c97856e8d1f13c7f35817f81a612f89af0e8a85c"),
}
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cpu-background-remover"


def model_path(name):
    file, sha = MODELS[name]
    path = CACHE / file
    if path.exists():
        return path
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {file} (once)", file=sys.stderr)
    with urllib.request.urlopen(RELEASE + file, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit("The downloaded model is not the expected file. Nothing was saved.")
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.replace(path)
    return path


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,width,height,r_frame_rate:stream_side_data=rotation:format=duration",
                        "-of", "json", path], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Cannot read {path}: {r.stderr.strip()}")
    info = json.loads(r.stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if not video:
        sys.exit(f"There is no picture in {path}")
    w, h = video["width"], video["height"]
    if any(abs(int(d.get("rotation") or 0)) in (90, 270) for d in video.get("side_data_list", [])):
        w, h = h, w  # phones store upright video lying down
    return {"w": w, "h": h, "rate": video["r_frame_rate"],
            "sound": any(s["codec_type"] == "audio" for s in info["streams"]),
            "seconds": float(info["format"].get("duration") or 0)}


def colour(text):
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", text):
        raise ValueError(f"{text} is not a colour like #1E90FF")
    text = text.lstrip("#")
    return [int(text[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def encoder(info, mode, source, cut, out):
    pix = "rgba" if mode == "alpha" else "rgb24"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{info['w']}x{info['h']}",
           "-r", info["rate"], "-i", "-", *cut, "-i", source, "-map", "0:v"]
    if info["sound"]:
        cmd += ["-map", "1:a:0"]
    if mode == "alpha":
        cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16", "-c:a", "pcm_s16le"]
    else:  # H.264 needs even sizes
        cmd += ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    return cmd + ["-shortest", out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--mode", default="alpha", choices=["alpha", "green", "color", "image"])
    ap.add_argument("--bg", help="colour for --mode color, picture for --mode image")
    ap.add_argument("--model", default="fast", choices=list(MODELS), help="fine = finer edges, much slower")
    ap.add_argument("--start", type=float, default=0, help="start at this second")
    ap.add_argument("--duration", type=float, help="only this many seconds, good for a test")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()

    out = a.output or f"{os.path.splitext(a.input)[0]}_{a.mode}." + ("mov" if a.mode == "alpha" else "mp4")
    if os.path.exists(out):
        sys.exit(f"{out} is already there. Delete it or choose another name with -o.")
    if a.mode in ("color", "image") and not a.bg:
        sys.exit(f"--mode {a.mode} needs --bg")
    info = probe(a.input)
    w, h = info["w"], info["h"]

    import numpy as np
    import onnxruntime as ort

    if a.mode == "color":
        try:
            back = np.array(colour(a.bg), np.float32)
        except ValueError as e:
            sys.exit(str(e))
    elif a.mode == "image":
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", a.bg, "-vf",
                            f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if r.returncode:
            sys.exit(f"Cannot read {a.bg}: {r.stderr.decode().strip()}")
        back = np.frombuffer(r.stdout, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
    else:
        back = np.array([0, 1, 0], np.float32)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = a.threads
    net = ort.InferenceSession(str(model_path(a.model)), opts, providers=["CPUExecutionProvider"])

    cut = (["-ss", str(a.start)] if a.start else []) + (["-t", str(a.duration)] if a.duration else [])
    seconds = max(0, info["seconds"] - a.start)
    seconds = min(seconds, a.duration) if a.duration else seconds
    num, den = map(int, info["rate"].split("/"))
    total = round(seconds * num / den)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", *cut, "-i", a.input, "-map", "0:v:0", "-vf", f"fps={info['rate']}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(encoder(info, a.mode, a.input, cut, out), stdin=subprocess.PIPE)

    memory = [np.zeros([1, 1, 1, 1], np.float32)] * 4  # the model remembers earlier frames, so edges do not flicker
    small = np.array([min(1.0, 480 / max(w, h))], np.float32)
    n, t0 = 0, time.time()
    while len(buf := dec.stdout.read(w * h * 3)) == w * h * 3:
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).astype(np.float32) / 255
        person, alpha, *memory = net.run(None, {"src": frame.transpose(2, 0, 1)[None], "downsample_ratio": small,
                                                **{f"r{i + 1}i": m for i, m in enumerate(memory)}})
        person, alpha = person[0].transpose(1, 2, 0), alpha[0].transpose(1, 2, 0)
        img = np.concatenate([person, alpha], 2) if a.mode == "alpha" else person * alpha + back * (1 - alpha)
        enc.stdin.write((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        n += 1
        if n % 10 == 0:
            speed = n / (time.time() - t0)
            print(f"\r{n}/{max(total, n)} frames, {speed:.1f} per second, {max(0, total - n) / speed / 60:.1f} min left  ",
                  end="", file=sys.stderr, flush=True)
    enc.stdin.close()
    if enc.wait() or dec.wait() or not n:
        sys.exit("\nffmpeg stopped with an error, the result is not complete")
    print(f"\n{n} frames in {(time.time() - t0) / 60:.1f} min: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
