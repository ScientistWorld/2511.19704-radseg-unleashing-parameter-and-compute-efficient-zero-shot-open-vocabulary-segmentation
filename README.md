# RADSeg: Unleashing Parameter and Compute Efficient Zero-Shot Open-Vocabulary Segmentation Using Agglomerative Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.19704"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.19704-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.19704](https://arxiv.org/abs/2511.19704) |
|:---|:---|

## Summary

RADSeg proposes a training-free approach to open-vocabulary semantic segmentation. It uses RADIOv3 dense features aligned through a SigLIP2 language adaptor, then refines text-to-patch similarities with self-correlation modules to produce pixel-level masks for arbitrary class names.

## Problem

Can a zero-shot vision system produce accurate pixel-level semantic masks for arbitrary text categories without task-specific segmentation training?

## Run it

```bash
pip install sciworld
sw research 2511.19704 --mode innovate --agent claude-code
sw evaluate 2511.19704
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

