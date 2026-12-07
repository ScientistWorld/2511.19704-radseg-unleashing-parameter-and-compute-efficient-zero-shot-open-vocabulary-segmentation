"""One-time builder for the hidden test store (`eval/test/heldout.dat`).

Run once, with the full COCO-Stuff 164k val2017 label maps extracted, *before*
`scripts/download.sh` prunes the hidden half of them.  It

  1. splits the 5000 val2017 images into two halves with a salted hash
     (2500 hidden test images, 2500 visible development images),
  2. writes the visible id list for `scripts/download.sh` / `eval/train/`,
  3. packs the hidden half (image ids, image checksums, sizes and raw
     COCO-Stuff label PNG bytes) into one obfuscated file that only
     `eval/test/evaluate.py` decodes, in memory, after a method has returned.

Pure standard library, so it runs on a login node without numpy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

SPLIT_SALT = b"radseg-gym-heldout-v3"
N_TEST = 2500
MAGIC = b"RGHOLD1\n"
KEY = b"coco-stuff-ovss-heldout-store-v3"


def keystream(n: int) -> bytes:
    blocks = []
    for i in range((n + 31) // 32):
        blocks.append(hashlib.sha256(KEY + i.to_bytes(8, "big")).digest())
    return b"".join(blocks)[:n]


def xor_bytes(data: bytes) -> bytes:
    ks = keystream(len(data))
    return (int.from_bytes(data, "big") ^ int.from_bytes(ks, "big")).to_bytes(len(data), "big")


def png_size(raw: bytes) -> tuple[int, int]:
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    w, h = struct.unpack(">II", raw[16:24])
    return h, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=ROOT / "data/downloads/coco_stuff164k/val2017")
    ap.add_argument("--images", type=Path, default=ROOT / "data/downloads/coco/val2017")
    ap.add_argument("--store", type=Path, default=HERE / "heldout.dat")
    ap.add_argument("--visible-out", type=Path, nargs="+",
                    default=[ROOT / "data/coco_stuff_visible_ids.txt", ROOT / "eval/train/visible_ids.txt"])
    args = ap.parse_args()

    ids = sorted(int(p.stem) for p in args.labels.glob("*.png"))
    if len(ids) != 5000:
        raise SystemExit(f"expected the full 5000 val2017 label maps, found {len(ids)}")
    order = sorted(ids, key=lambda i: hashlib.sha256(SPLIT_SALT + b":" + str(i).encode()).digest())
    test_ids, visible_ids = order[:N_TEST], sorted(order[N_TEST:])

    for out in args.visible_out:
        out.write_text("".join(f"{i}\n" for i in visible_ids))

    index = []
    blobs = []
    off = 0
    for k, image_id in enumerate(test_ids):  # hashed order == anonymised order
        raw = (args.labels / f"{image_id:012d}.png").read_bytes()
        jpg = (args.images / f"{image_id:012d}.jpg").read_bytes()
        h, w = png_size(raw)
        index.append({
            "key": f"img_{k:05d}",
            "coco_id": image_id,
            "jpg_sha256": hashlib.sha256(jpg).hexdigest(),
            "h": h,
            "w": w,
            "off": off,
            "len": len(raw),
        })
        blobs.append(raw)
        off += len(raw)
    header = json.dumps({"n": len(index), "split_salt": SPLIT_SALT.decode(), "index": index}).encode()
    payload = struct.pack(">I", len(header)) + header + b"".join(blobs)
    args.store.write_bytes(MAGIC + xor_bytes(payload))
    print(f"wrote {args.store} ({args.store.stat().st_size / 1e6:.1f} MB, {len(index)} hidden images); "
          f"{len(visible_ids)} visible ids -> {[str(p) for p in args.visible_out]}")


if __name__ == "__main__":
    main()
