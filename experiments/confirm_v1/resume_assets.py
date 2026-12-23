"""CPU fallback for slow downloads. Range requests, pinned version and final SHA256."""

from concurrent.futures import ThreadPoolExecutor
import time, urllib.request, shutil
from .assets import ROOT, REV, SHARDS, digest, MS


def part(args):
    name, a, b = args
    target = ROOT / f"{name}.{a}-{b}.chunk"
    if target.exists() and target.stat().st_size == b - a:
        return target
    for i in range(8):
        host = ["huggingface.co", "hf-mirror.com", "www.modelscope.cn"][i % 3]
        address = (
            f"Qwen/Qwen3-4B/resolve/{REV}"
            if i % 3 != 2
            else f"models/Qwen/Qwen3-4B/resolve/{MS}"
        )
        try:
            req = urllib.request.Request(
                f"https://{host}/{address}/{name}",
                headers={"Range": f"bytes={a}-{b-1}"},
            )
            with urllib.request.urlopen(req, timeout=70) as r:
                if r.status != 206 or not r.headers["Content-Range"].startswith(
                    f"bytes {a}-{b-1}/"
                ):
                    raise ValueError("range")
                with target.open("wb") as t:
                    shutil.copyfileobj(r, t, 1024**2)
            if target.stat().st_size == b - a:
                return target
        except Exception as e:
            print("retry", a, type(e).__name__)
            time.sleep(2)
    raise RuntimeError(args)


def main():
    for i, size in enumerate([3957900840, 3987450520, 99630640], 1):
        name = f"model-{i:05d}-of-00003.safetensors"
        f = ROOT / name
        if f.exists():
            if digest(f) != SHARDS[i - 1]:
                raise ValueError(f)
            continue
        old = ROOT / (name + ".part")
        start = old.stat().st_size if old.exists() else 0
        chunk = 32 * 1024**2
        with ThreadPoolExecutor(10) as pool:
            paths = list(
                pool.map(
                    part,
                    [
                        (name, a, min(size, a + chunk))
                        for a in range(start, size, chunk)
                    ],
                )
            )
        tmp = ROOT / (name + ".joined")
        with tmp.open("wb") as t:
            if start:
                with old.open("rb") as s:
                    for a in range(0, start, 1024**2):
                        t.write(s.read(min(1024**2, start - a)))
            for p in paths:
                with p.open("rb") as s:
                    shutil.copyfileobj(s, t, 1024**2)
        if digest(tmp) != SHARDS[i - 1]:
            raise ValueError(name)
        tmp.replace(f)
        for p in paths:
            p.unlink()
        print("VERIFIED", name)


if __name__ == "__main__":
    main()
