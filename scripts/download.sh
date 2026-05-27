#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~8.5 GB (COCO 2017 val/annotations,
# COCO-Stuff 164k annotations, RADIOv3-base checkpoint, SigLIP2-SO400M model).
# Estimated disk usage after extraction: ~9.5 GB.
#
# This script writes only to workspace-local paths so a fresh clone can
# repopulate `data/downloads/` without relying on machine-local caches.

set -e

cd /home/user

mkdir -p data/downloads/coco data/downloads/torch/hub/checkpoints

if [ ! -d data/downloads/coco/val2017 ]; then
  wget -nc http://images.cocodataset.org/zips/val2017.zip -P data/downloads/coco
  unzip -n data/downloads/coco/val2017.zip -d data/downloads/coco
fi

if [ ! -f data/downloads/coco/annotations/instances_val2017.json ]; then
  wget -nc http://images.cocodataset.org/annotations/annotations_trainval2017.zip -P data/downloads/coco
  unzip -n data/downloads/coco/annotations_trainval2017.zip -d data/downloads/coco
fi

mkdir -p data/downloads/coco_stuff164k
if [ ! -d data/downloads/coco_stuff164k/val2017 ]; then
  curl -L --fail -o data/downloads/coco_stuff164k/stuffthingmaps_trainval2017.zip \
    https://calvin-vision.net/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
  unzip -n data/downloads/coco_stuff164k/stuffthingmaps_trainval2017.zip -d data/downloads/coco_stuff164k
fi

if [ ! -f data/downloads/torch/hub/checkpoints/c-radio_v3-b_half.pth.tar ]; then
  curl -L --fail -o data/downloads/torch/hub/checkpoints/c-radio_v3-b_half.pth.tar \
    'https://huggingface.co/nvidia/C-RADIOv3-B/resolve/main/c-radio_v3-b_half.pth.tar?download=true'
fi

mkdir -p data/downloads/siglip2-so400m-patch16-naflex
if [ ! -f data/downloads/siglip2-so400m-patch16-naflex/model.safetensors ]; then
  for f in .gitattributes README.md config.json model.safetensors preprocessor_config.json \
    special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json; do
    curl -L --fail -C - -o "data/downloads/siglip2-so400m-patch16-naflex/${f}" \
      "https://huggingface.co/google/siglip2-so400m-patch16-naflex/resolve/main/${f}?download=true"
  done
fi
