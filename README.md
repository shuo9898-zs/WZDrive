# WZDrive

WZDrive predicts ego-vehicle trajectories in roadway work zones using multimodal data from a human-in-the-loop driving simulator. It observes **2 seconds** of driving history and predicts **5 seconds** of future motion at **5 Hz**.

[Paper](https://arxiv.org/abs/2610.12747) · [Project page](https://shuo9898-zs.github.io/wzdrive/) · [Dataset on Hugging Face](https://huggingface.co/datasets/shuoz/WZDrive) · [Checkpoints on Hugging Face](https://huggingface.co/shuoz/WZDrive-checkpoints) · [Agent skill](.agents/skills/wzdrive/SKILL.md)

[![WZDrive preview showing an instrumented driving-simulator scene in a roadway work zone](docs/images/wzdrive-preview.jpg)](https://huggingface.co/datasets/shuoz/WZDrive#video-preview)

## Get started

Run the CPU smoke test with Python 3.10 or later in a Python environment with PyTorch support.

```bash
git clone https://github.com/shuo9898-zs/WZDrive.git
cd WZDrive
python -m pip install -e ./code/ours
python smoke_test.py
```

The smoke test uses a bundled training example and random weights. A successful run reports a finite prediction of shape `[1, 6, 25, 2]`.

| I want to… | Start here |
| --- | --- |
| Browse the 11-second video, six example views, or scene metadata | [Dataset preview](https://huggingface.co/datasets/shuoz/WZDrive#video-preview) |
| Restore the full training, validation, and test tensors | [Reproduction guide](docs/REPRODUCIBILITY.md#restore-the-processed-data) |
| Find a paper checkpoint and its dependencies | [Baseline guide](docs/BASELINES.md) · [Checkpoint index](https://huggingface.co/shuoz/WZDrive-checkpoints/blob/main/INDEX.json) |
| Let a coding agent download, verify, or run WZDrive | [WZDrive `SKILL.md`](.agents/skills/wzdrive/SKILL.md) · [Docker quick start](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/tools/docker/README.md) |

## Dataset and weights

The full dataset has **26,892 trajectory windows** across train, validation, and test. It includes front, left, right, and rear camera streams, segmentation, merged driving UI, gaze, telemetry, and processed tensors. The GitHub samples comprise 12 multimodal tensors, 6 basic-format tensors, and one observation window of media and CSVs. All bundled samples belong to the training split for one participant.

| Front camera | Rear camera |
| :---: | :---: |
| ![Front camera showing the simulated street ahead](docs/images/front.png) | ![Rear camera showing the simulated street behind the vehicle](docs/images/back.png) |
| **Color segmentation** | **Merged driving UI with gaze overlay** |
| ![Semantic segmentation of the same intersection](docs/images/segmentation_color.png) | ![Driving interface with a gaze marker and rear-view inset](docs/images/merged_ui.jpg) |

The four example images come from the same observation window. [Preview provenance](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/preview/preview_manifest.json)

The Hugging Face model repository provides **14 confirmed checkpoints** for the paper's Tables 1 and 2 and **3 separately labeled WZDrive AnchorCal candidates**. The model card records the match status of each row and the required dependencies. [Checkpoint card](https://huggingface.co/shuoz/WZDrive-checkpoints)

## Repository layout

| Path | Contents |
| --- | --- |
| [`code/ours/`](code/ours/) | WZDrive implementation and six-stage training through AnchorCal, under the Python package name `wztarf` |
| [`code/baselines/`](code/baselines/) | Baseline implementations and work-zone adapters |
| [`data/`](data/) | Small training-only subset and its [sample manifest](data/sample_manifest.json) |
| [`run.py`](run.py) and [`smoke_test.py`](smoke_test.py) | Training, evaluation, dataset validation, and local smoke test |
| [`docs/`](docs/) | Reproduction steps, baseline guide, and preview images |
| [`.agents/skills/wzdrive/SKILL.md`](.agents/skills/wzdrive/SKILL.md) | Executable workflows for coding agents |

## Citation and attribution

Shuo Zhang, Aman Sunesh, Semiha Ergan, and Kaan Ozbay. *Trajectory Prediction for Autonomous Driving in Road Construction Zones Using Human-in-the-Loop Driving Data*. 2026. [arXiv:2610.12747](https://arxiv.org/abs/2610.12747)

Keep the included upstream licenses and citations with their respective components. The bundled DeMo and Forecast-MAE copies ship without standalone license files. Third-party code and participant data remain subject to their respective terms.
