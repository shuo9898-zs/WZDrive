---
name: wzdrive
description: Run the WZDrive trajectory-prediction smoke test, retrieve and verify selected Hugging Face data or baseline checkpoints, or prepare a WZDrive training or evaluation run with the released splits.
---

# WZDrive

Use the [GitHub repository](https://github.com/shuo9898-zs/WZDrive) for model code and the small training subset, the [Hugging Face dataset](https://huggingface.co/datasets/shuoz/WZDrive) for full data, and the [Hugging Face model repository](https://huggingface.co/shuoz/WZDrive-checkpoints) for archived weights. Run the commands from the GitHub repository root. For metadata or previews, read the [dataset card](https://huggingface.co/datasets/shuoz/WZDrive) or [checkpoint index](https://huggingface.co/shuoz/WZDrive-checkpoints/blob/main/INDEX.json) first. Both Hugging Face repositories support anonymous downloads.

## Run the code locally

Use Python 3.10 or later in an environment with PyTorch support.

```bash
python -m pip install -e ./code/ours
python smoke_test.py
```

Expect 12 multimodal training examples and a finite `[1, 6, 25, 2]` prediction from random weights. Use this result as a smoke test. The bundled samples come from one participant in the training split.

## Fetch and verify one artifact

Use Python 3.12 or later for the artifact tool. Download its two source files once, then select the command that matches the request.

```bash
python -m pip install huggingface_hub zstandard
hf download shuoz/WZDrive tools/docker/source/fetch.py tools/docker/source/restore.py --repo-type dataset --local-dir output/wzdrive
```

```bash
# Preview media and the scene metadata CSVs.
python output/wzdrive/tools/docker/source/fetch.py --output output/wzdrive data --component preview

# Example: fetch the confirmed GRU checkpoint and verify it against its release SHA256.
python output/wzdrive/tools/docker/source/fetch.py --output output/wzdrive models --model GRU
python output/wzdrive/tools/docker/source/fetch.py --output output/wzdrive verify models --model GRU

# Full training/validation/test tensors. About 554 MB downloaded and 16.41 GB restored.
python output/wzdrive/tools/docker/source/fetch.py --output output/wzdrive data --component processed --restore
```

Validate the full tensor splits in the model environment from the smoke test section.

```bash
python run.py verify-data --data-root output/wzdrive/restored/Data
```

Use `support` for merged UI, segmentation, gaze, telemetry, and support files. Use `camera_front`, `camera_left`, `camera_right`, or `camera_back` for a specific camera. Choose `all` for the full archive and allow about 368 GB for downloads plus extracted files. For Docker, media alignment, or revision pinning, use the [artifact skill](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/skills/wzdrive-artifacts/SKILL.md). For a different baseline, match model, condition, and dependencies from the checkpoint index. Add `--group all --model WZDrive` to the `models` subcommand when the request explicitly calls for the three WZDrive seed candidates.

## Train or evaluate an experiment

Use the [reproduction guide](../../../docs/REPRODUCIBILITY.md) for launch commands and the [baseline guide](../../../docs/BASELINES.md) for model-specific entry points. Keep the original splits and both lap directories. Reserve TEST for final evaluation. The launcher evaluates WZDrive AnchorCal checkpoints. Select a baseline's own runner and verify its code and dependency compatibility before executing its checkpoint. Treat the archived WZDrive seeds as candidates with unverified correspondence to the paper aggregate. Report which Git commit, artifact revision, files, and evaluation split were actually used.
