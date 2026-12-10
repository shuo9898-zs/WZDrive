# Reproduce WZDrive

The [CPU smoke test](../README.md#get-started) checks the code with the training-only GitHub subset. Use the Hugging Face processed archive for the full experiment.

## Restore the processed data

From the repository root, use Python 3.12 or later for the download tools. The commands fetch and verify about **554 MB** of compressed tensors, then restore about **16.41 GB** of local data. The [Docker setup](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/tools/docker/README.md) provides the same download and verification workflow.

```bash
python -m pip install huggingface_hub zstandard
hf download shuoz/WZDrive tools/docker/source/fetch.py tools/docker/source/restore.py --repo-type dataset --local-dir output/wzdrive
python output/wzdrive/tools/docker/source/fetch.py --output output/wzdrive data --component processed --restore
```

The download tool verifies the archives before extraction. The two processed lap folders land under `output/wzdrive/restored/Data/`. Keep the lap folders separate because some sample filenames occur in both laps. `run.py` accepts that layout and the GitHub sample layout under `data/multimodal/`.

Validate the restored dataset in the model environment. The expected counts are 22,540 train, 2,119 validation, and 2,233 test.

```bash
python -m pip install -e ./code/ours
python run.py verify-data --data-root output/wzdrive/restored/Data
```

To work with four-view images, merged UI, segmentation, or gaze in addition to tensors, select the relevant archive components using the [dataset card](https://huggingface.co/datasets/shuoz/WZDrive) and [artifact skill](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/skills/wzdrive-artifacts/SKILL.md). For model inputs, align media using `pt_windows.json`, the lap-aware `window_id`, and the observation interval.

## Train or evaluate WZDrive

The training pipeline runs Phase A → Phase B → ProgressFix → HeadOnly → Direct-K6 → AnchorCal. This example uses CUDA and writes the final checkpoint to `code/ours/checkpoints/wzdrive_run/canonical_stages/anchor_calibrated.pt`.

```bash
python run.py train --data-root output/wzdrive/restored/Data --run-id wzdrive_run --device cuda
python run.py evaluate --data-root output/wzdrive/restored/Data --checkpoint "$PWD/code/ours/checkpoints/wzdrive_run/canonical_stages/anchor_calibrated.pt" --split val --device cuda
```

Use validation for development and reserve `--split test` for final evaluation. `--limit 2` checks evaluation on two samples. Report that run as a smoke test. For archived weights, consult the [checkpoint index](https://huggingface.co/shuoz/WZDrive-checkpoints/blob/main/INDEX.json) before choosing a model or condition. Evaluate a trusted WZDrive AnchorCal checkpoint with `run.py evaluate`; each baseline has its own runner and environment.

## Bundled media sample

`data/wz_multimodal_data/P10/S1_normal/lap1` contains the original-format observation window for `P10_S1_normal_WZ1_s0000.pt`. It includes front, left, and right camera images, raw and color segmentation, the driving and merged UIs, and gaze and vehicle CSV rows. It preserves original filenames, absolute capture timestamps, and index structure. The first merge-log row references an earlier UI frame absent from the source collection. Full media and the rear camera are in the Hugging Face dataset.
