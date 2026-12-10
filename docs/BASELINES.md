# Baselines and checkpoints

The adapters in [`code/baselines`](../code/baselines) use several model-specific environments. Full data is on [Hugging Face](https://huggingface.co/datasets/shuoz/WZDrive); archived weights, conditions, hashes and dependencies are listed in the [checkpoint index](https://huggingface.co/shuoz/WZDrive-checkpoints/blob/main/INDEX.json) and [model card](https://huggingface.co/shuoz/WZDrive-checkpoints).

**Paper Table 1 uses K=1; Table 2 uses K=6.** Historical checkpoint paths retain `confirmed/table2/` for paper Table 1 and `confirmed/table3/` for paper Table 2. Use the index's `table` field to identify the current paper table.

## What is available

| Model | Paper table | Archived checkpoint status | Code in this repository |
|---|---:|---|---|
| Stay / CV | 1 | Analytic; no trained weights | [CV runner](../code/baselines/basic/cv.py); no dedicated Stay command advertised |
| LSTM / Transformer | 1 | Confirmed context-model weights | [Ego LSTM](../code/baselines/basic/lstm_ego.py), [ego Transformer](../code/baselines/basic/transformer_ego.py); exact context-model source was not located |
| GRU | 1 | Confirmed context-model weight | [Context GRU trainer](../code/baselines/basic/gru_context_ablation.py); [ego GRU](../code/baselines/basic/gru_ego.py) is a separate variant |
| PGP | 2 | Confirmed No-WZ and With-WZ | [Work-zone runner](../code/baselines/PGP/run_workzone_pgp_finalpt.py) |
| MTR | 2 | Confirmed No-WZ and With-WZ | [Work-zone runner](../code/baselines/MTR/tools/run_workzone_mtr_finalpt.py) |
| Forecast-MAE | 2 | Confirmed No-WZ and With-WZ | [Work-zone runner](../code/baselines/forecast-mae/run_workzone_forecast_mae_finalpt.py) |
| LAformer | 2 | Confirmed No-WZ and With-WZ | [Work-zone runner](../code/baselines/LAformer/src/run_workzone_laformer_finalpt.py) |
| DeMo | 2 | Confirmed No-WZ and With-WZ | [Work-zone runner](../code/baselines/DeMo/run_workzone_demo_finalpt.py) |
| RouteFormer | 2 | Both conditions omitted: unmatched | [Source and setup](../code/baselines/RouteFormer/README.md); requires aligned images and `pt_windows.json` |
| MM-GRU (ours) | 2 | With-WZ confirmed; No-WZ omitted: unmatched | [MM-GRU runner](../code/baselines/basic/mm_gru.py) |
| QCNet | Not in the indexed paper tables | No checkpoint published in this collection | [Work-zone runner](../code/baselines/QCNet/run_workzone_qcnet_finalpt.py) |

The collection contains **14 confirmed table checkpoints**. WZDrive's three AnchorCal seeds are separate **candidates** under `candidates/wzdrive/`; their complete three-seed correspondence to the paper's mean and standard deviation remains unresolved. Confirmed associations describe archived evidence, rather than a fresh reproduction run.

## Run a small baseline check

From the repository root, with PyTorch installed:

```bash
python code/baselines/basic/cv.py --fps 5 --data-root data/basic --split train
```

This evaluates the six bundled legacy-format training examples and writes metrics under `runs/`. It checks execution on the subset; it does not reproduce the paper benchmark. The subset has no validation or test split.

For other models, follow the corresponding source README and inspect the linked runner's `--help` inside its own environment. MTR needs its compiled operators; DeMo has additional Mamba dependencies. Several adapters train before evaluating and do not expose a standalone checkpoint-evaluation flag. The repository's `run.py` dispatches WZDrive commands only.

MM-GRU has a native evaluation path for its confirmed With-WZ checkpoint:

```bash
python code/baselines/basic/mm_gru.py --eval-only \
  --data-roots "/absolute/restored/Data/processed_final_lap1,/absolute/restored/Data/processed_final_lap2" \
  --ckpt /absolute/checkpoints/confirmed/table3/mm_gru/with_wz/best.pt
```

It requires both full lap roots and the exact train/validation/test counts, so it cannot evaluate the bundled subset. Source/checkpoint compatibility was checked statically; a fresh inference run is not claimed.

## Data and checkpoint compatibility

- Basic ego predictors and CV read the legacy `data/basic/5hz/{split}` format. MM-GRU and the shared work-zone adapters read the processed multimodal lap trees. Restored Hugging Face data uses `Data/processed_final_lap{1,2}/5hz/{train,val,test}`; pass the actual lap roots through each runner's supported arguments.
- Keep MTR's shared `assets/mtr/intention_points.pkl` and configure its decoder asset path. Keep each LAformer `stage1_best.bin` with the same condition's stage-two `best.bin`.
- The archived Table 1 LSTM/Transformer weights require their missing context-model implementations; the included ego variants do not establish compatibility. Check architecture, saved configuration and feature settings before loading any weight.
- The [Docker artifact tools](https://huggingface.co/datasets/shuoz/WZDrive/blob/main/tools/docker/README.md) download and verify weights and data. Baseline inference still requires the model's own environment.

## Upstream attribution

Retain the original notices and citations. Primary references include [PGP and its license](https://github.com/nachiket92/PGP/blob/main/LICENSE), [MTR and its license](https://github.com/sshaoshuai/MTR/blob/master/LICENSE), [DeMo](https://github.com/LogosIntelligenceLab/DeMo) and [Forecast-MAE](https://github.com/jchengai/forecast-mae). Additional bundled notices are beside [LAformer](../code/baselines/LAformer/LICENSE), [QCNet](../code/baselines/QCNet/LICENSE) and [RouteFormer](../code/baselines/RouteFormer/LICENSE). This guide assigns no new source-code or checkpoint license.
