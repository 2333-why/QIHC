"""Run once on the connected CPU host. No repository code is downloaded."""

from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, time, urllib.request, shutil
from pathlib import Path

BASE = Path(os.getenv("QIHC_BASE", "/inspire/hdd/global_user/czxs25210022/why"))
DATA = BASE / "data/confirm-v1/MUTAG.zip"
ROOT = BASE / "models/Qwen3-4B-1cfa9a72"
REV = "1cfa9a7208912126459214e8b04321603b3df60c"
MS = "8cd0101f70cac4f1efcebc979faf483558e39297"
MUT = "c419bdc853c367d2d83da4973c45100954ae15e10f5ae2cddde6ca431f8207f6"
SHARDS = [
    "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
]


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(p, urls, sha):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if sha and digest(p) != sha:
            raise ValueError(p)
        return
    t = p.with_suffix(p.suffix + ".part")
    for u in urls * 2:
        try:
            with urllib.request.urlopen(u, timeout=90) as r, t.open("wb") as f:
                shutil.copyfileobj(r, f, 4 * 1024**2)
            if sha and digest(t) != sha:
                raise ValueError("digest")
            if p.suffix == ".json":
                json.loads(t.read_bytes())
            t.replace(p)
            print("OK", p.name, flush=True)
            return
        except Exception as e:
            print(p.name, type(e).__name__, flush=True)
    raise RuntimeError(p)


def get(name):
    sha = SHARDS[int(name[6:11]) - 1] if name.endswith(".safetensors") else None
    urls = [
        f"https://{host}/Qwen/Qwen3-4B/resolve/{REV}/{name}"
        for host in ("huggingface.co", "hf-mirror.com")
    ]
    if sha:
        urls.insert(
            0, f"https://www.modelscope.cn/models/Qwen/Qwen3-4B/resolve/{MS}/{name}"
        )
    fetch(ROOT / name, urls, sha)


if __name__ == "__main__":
    fetch(DATA, ["https://www.chrsmrrs.com/graphkerneldatasets/MUTAG.zip"], MUT)
    files = [
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "LICENSE",
    ] + [f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, files))
    print("READY", flush=True)
