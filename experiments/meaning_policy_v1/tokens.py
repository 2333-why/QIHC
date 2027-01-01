"""Release the actual token IDs so a four-gram audit needs no model or tokenizer."""

import gzip
import json
from . import design as d

TARGET = d.ROOT / "tokens.json.gz"


def main():
    from transformers import AutoTokenizer

    with d.worker_lock(d.ROOT / "tokens.lock"):
        meta, cs = d.inputs()
        data = {}
        for lane in d.LANES:
            root, ident = d.model(lane)
            tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
            v = d.encode(tok, cs)
            d.need(
                dict(model=ident, **d.prev.spec(v)) == meta["models"][str(lane)],
                "identical tokenizer and order",
            )
            data[str(lane)] = [v[0], v[2]]
            print("ENCODED", lane, len(v[2]), flush=True)
        body = json.dumps(data, allow_nan=False).encode()
        if not TARGET.exists():
            tmp = TARGET.with_suffix(".part")
            tmp.write_bytes(gzip.compress(body, compresslevel=4, mtime=0))
            tmp.replace(TARGET)
        d.need(gzip.decompress(TARGET.read_bytes()) == body, "same evidence")
        print("TOKENS", d.digest(TARGET), TARGET.stat().st_size)


if __name__ == "__main__":
    main()
