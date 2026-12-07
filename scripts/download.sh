#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs.  Idempotent: every step is skipped when its files
# are already present.  Writes only to workspace-local paths (data/downloads/).
#
#   data/downloads/coco/val2017/               COCO 2017 val images (all 5000)
#   data/downloads/coco_stuff164k/val2017/     COCO-Stuff 164k label maps of the
#                                              2500 *visible* val images only
#                                              (ids in data/coco_stuff_visible_ids.txt);
#                                              the other half is the hidden test
#   data/downloads/torch/hub/checkpoints/      C-RADIOv3-B checkpoint
#   data/downloads/siglip2-so400m-patch16-naflex/  SigLIP2 text tower / tokenizer
#   data/downloads/sam/                        SAM ViT-H checkpoint (only its prompt
#                                              encoder + mask decoder are used, by the
#                                              paper's RADSeg+ refinement variant)
#
# Estimated download: ~7.5 GB (val2017 0.8 GB, stuffthingmaps 0.7 GB transient,
# RADIO 0.2 GB, SigLIP2 4.5 GB, SAM-H 2.5 GB).  Disk after cleanup: ~8 GB.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/coco data/downloads/torch/hub/checkpoints data/downloads/coco_stuff164k/val2017 data/downloads/sam

# COCO 2017 val images.
if [ ! -d data/downloads/coco/val2017 ] || [ "$(ls data/downloads/coco/val2017 | wc -l)" -lt 5000 ]; then
  wget -nc http://images.cocodataset.org/zips/val2017.zip -P data/downloads/coco
  unzip -n -q data/downloads/coco/val2017.zip -d data/downloads/coco
  rm -f data/downloads/coco/val2017.zip
fi

# COCO-Stuff 164k label maps: extract the visible half only, never keep the
# archive (it also holds the hidden test labels).
if [ ! -f data/downloads/coco_stuff164k/.visible_complete ]; then
  mkdir -p eval/test/.downloads
  TMPZIP="$(mktemp -d eval/test/.downloads/labels.XXXXXX)"
  curl -L --fail -o "$TMPZIP/stuffthingmaps_trainval2017.zip" \
    https://calvin-vision.net/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
  python3 - "$TMPZIP/stuffthingmaps_trainval2017.zip" data/coco_stuff_visible_ids.txt \
    data/downloads/coco_stuff164k/val2017 <<'PY'
import sys
import zipfile
from pathlib import Path

zip_path, ids_path, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
wanted = {f"{int(x):012d}.png" for x in ids_path.read_text().split()}
n = 0
with zipfile.ZipFile(zip_path) as zf:
    for info in zf.infolist():
        name = info.filename
        if name.startswith("val2017/") and Path(name).name in wanted:
            (out_dir / Path(name).name).write_bytes(zf.read(info))
            n += 1
if n != len(wanted):
    raise SystemExit(f"extracted {n} of {len(wanted)} visible label maps")
print(f"extracted {n} visible COCO-Stuff label maps")
PY
  rm -rf "$TMPZIP"
  touch data/downloads/coco_stuff164k/.visible_complete
fi
# Remove any label map outside the visible list (e.g. left by an older version
# of this script that extracted the whole archive).
python3 - data/coco_stuff_visible_ids.txt data/downloads/coco_stuff164k <<'PY'
import sys
from pathlib import Path

wanted = {f"{int(x):012d}.png" for x in Path(sys.argv[1]).read_text().split()}
root = Path(sys.argv[2])
removed = 0
for p in root.rglob("*.png"):
    if p.parent.name != "val2017" or p.name not in wanted:
        p.unlink()
        removed += 1
for p in root.glob("*.zip"):
    p.unlink()
if removed:
    print(f"removed {removed} label maps outside the visible split")
PY
rm -f data/downloads/coco/annotations/instances_val2017.json data/downloads/coco/annotations_trainval2017.zip

# C-RADIOv3-B.
if [ ! -f data/downloads/torch/hub/checkpoints/c-radio_v3-b_half.pth.tar ]; then
  curl -L --fail -o data/downloads/torch/hub/checkpoints/c-radio_v3-b_half.pth.tar \
    'https://huggingface.co/nvidia/C-RADIOv3-B/resolve/main/c-radio_v3-b_half.pth.tar?download=true'
fi

# SigLIP2-SO400M (text tower and tokenizer used by RADIO's SigLIP2 adaptor).
mkdir -p data/downloads/siglip2-so400m-patch16-naflex
for f in .gitattributes README.md config.json model.safetensors preprocessor_config.json \
  special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json; do
  if [ ! -f "data/downloads/siglip2-so400m-patch16-naflex/${f}" ]; then
    curl -L --fail -C - -o "data/downloads/siglip2-so400m-patch16-naflex/${f}" \
      "https://huggingface.co/google/siglip2-so400m-patch16-naflex/resolve/main/${f}?download=true"
  fi
done

# SAM ViT-H (RADSeg+ refinement variant only).
if [ ! -f data/downloads/sam/sam_vit_h_4b8939.pth ]; then
  curl -L --fail -o data/downloads/sam/sam_vit_h_4b8939.pth.part \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
  mv data/downloads/sam/sam_vit_h_4b8939.pth.part data/downloads/sam/sam_vit_h_4b8939.pth
fi
