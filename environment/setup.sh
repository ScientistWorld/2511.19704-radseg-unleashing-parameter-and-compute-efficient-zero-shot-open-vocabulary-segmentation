#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
  timm==1.0.19 \
  segment-anything \
  opencv-python-headless \
  pillow \
  numpy \
  matplotlib \
  ftfy \
  regex \
  pyyaml \
  tqdm \
  "huggingface-hub>=0.30.0,<1.0" \
  transformers==4.52.4 \
  sentencepiece \
  protobuf \
  open-clip-torch \
  scipy \
  scikit-image \
  addict \
  yapf \
  typing_extensions \
  einops \
  pycocotools
