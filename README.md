# WZDrive

Code and a small data subset for ego-trajectory prediction in roadway work zones.

## Contents

- `code/ours`: six-stage WZDrive training through AnchorCal. The internal Python package name remains `wztarf` for compatibility.
- `code/baselines`: GRU, LSTM, Transformer, MM-GRU, CV/physics and published work-zone baseline adapters.
- `code/data_collection`: anonymized driver--worker collection-platform code for six scenarios, with setup instructions and agent-assisted setup guidance.
- `data/multimodal`: 12 processed examples from one participant (P10), covering six scenarios in each of two laps and all three work-zone types.
- `data/basic`: 6 legacy-format 5 Hz examples from the same participant for the basic predictors.
- `data/sample_manifest.json`: exact sample selection and sizes.
- `data/wz_multimodal_data/P10/S1_normal/lap1`: original-format media and CSV subset for `P10_S1_normal_WZ1_s0000.pt`, preserving original filenames, timestamps, columns, folder layout and index schema.

This subset demonstrates data structure and execution. It is **not the complete training/evaluation dataset** and cannot reproduce full-dataset paper metrics. No pretrained checkpoint, complete image collection or demo video is included.

All samples retain their original training-set membership. No validation or test samples are included; do not split this single participant across training and testing to report benchmark results.

## Quick check

### Data collection platform

See [the collection-platform README](code/data_collection/README.md) for its structure, requirements, and setup instructions. This folder contains Python collection code and SUMO configuration, not the custom packaged simulator, Unreal project/VR assets, vendor SDKs, or participant recordings. The separately supplied custom simulator is required for live collection.

For an offline syntax and resource-reference check, run:

```bash
python code/data_collection/tools/check_release.py
```

### Trajectory prediction model

Use Python 3.10+:

```bash
python -m pip install -e ./code/ours
python smoke_test.py
```

The check loads a processed example and verifies that the AnchorCal-enabled model outputs six trajectories with 25 two-dimensional positions each. It uses random weights, so it is not an accuracy evaluation.

## Full training

The included training chain is:

`Phase A → Phase B → ProgressFix → HeadOnly → Direct-K6 → AnchorCal`

For full training, provide the complete processed dataset under:

```text
/path/to/data/multimodal/processed_final_lap1/5hz/{train,val,test}/
/path/to/data/multimodal/processed_final_lap2/5hz/{train,val,test}/
```

Then run:

```bash
python run.py train --data-root /path/to/data --run-id wzdrive_run --device cuda
```

`run.py verify-data` checks full-dataset counts and therefore is not intended for the bundled small subset. Use `smoke_test.py` for the subset.

## Baseline data requirements

Ours, MM-GRU and the DeMo/Forecast-MAE/LAFormer/MTR/PGP/QCNet work-zone adapters read the shared multimodal `.pt` format. Basic predictors use `data/basic`. RouteFormer additionally requires aligned images and `pt_windows.json`. The original-format media subset covers only `P10_S1_normal_WZ1_s0000.pt` in lap1; use only that sample when testing media loading, or supply the full media tree for the other PT files. The media root is `data/wz_multimodal_data`.

The media subset contains the observation window (-1.8 to 0 seconds relative to the prediction anchor), including front/left/right cameras, color/raw segmentation, driving UI, merged UI, gaze and vehicle CSV rows. The first merge-log row references a UI frame before the window that is already absent from the source collection; that original reference is preserved, not fabricated. Future trajectory labels remain in the PT sample; future images are not included. Original absolute recording timestamps are retained for loader compatibility. Index counts are updated to describe this subset.

## Attribution and release status

Retain the included upstream licenses and citations. The supplied DeMo and Forecast-MAE copies lack a license file; confirm redistribution terms before publishing those directories. This package does not grant additional rights to third-party code or participant data.

Source-path metadata and internal handoff documents were removed from this copy. Numerical tensors were preserved. This is a local upload candidate; final consent/permissions and anonymous-link checks are still required before public sharing.
