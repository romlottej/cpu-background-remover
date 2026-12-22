import subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import bgremove


def clip(path, size="64x48", sound=True):
    snd = ["-f", "lavfi", "-i", "sine=duration=1"] if sound else []
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10:duration=1", *snd, str(path)], check=True)
    return str(path)


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "bgremove.py"), *args], capture_output=True, text=True)


def test_colour():
    assert bgremove.colour("#FF0000") == [1, 0, 0]
    with pytest.raises(ValueError):
        bgremove.colour("red")


def test_probe(tmp_path):
    i = bgremove.probe(clip(tmp_path / "a.mp4"))
    assert (i["w"], i["h"], i["rate"], i["sound"]) == (64, 48, "10/1", True)
    assert not bgremove.probe(clip(tmp_path / "b.mp4", sound=False))["sound"]


def test_does_not_overwrite(tmp_path):
    src = clip(tmp_path / "a.mp4")
    (tmp_path / "a_green.mp4").write_text("mine")
    r = run(src, "--mode", "green")
    assert r.returncode and "already there" in r.stderr
    assert (tmp_path / "a_green.mp4").read_text() == "mine"


def test_missing_background(tmp_path):
    assert "needs --bg" in run(clip(tmp_path / "a.mp4"), "--mode", "image").stderr


def test_wrong_download_is_refused(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(bgremove, "CACHE", tmp_path)
    monkeypatch.setattr(bgremove.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"something else"))
    with pytest.raises(SystemExit):
        bgremove.model_path("fast")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not (bgremove.CACHE / bgremove.MODELS["fast"][0]).exists(), reason="model not downloaded yet")
@pytest.mark.parametrize("mode,end,pix", [("alpha", "mov", "yuva444p"), ("green", "mp4", "yuv420p")])
def test_whole_run_with_odd_size(tmp_path, mode, end, pix):
    src = clip(tmp_path / "a.mkv", "321x181")
    r = run(src, "--mode", mode)
    assert r.returncode == 0, r.stderr
    info = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_type,pix_fmt,nb_read_frames",
                           "-of", "csv=p=0", str(tmp_path / f"a_{mode}.{end}")], capture_output=True, text=True).stdout
    assert pix in info and "audio" in info and ",10" in info
