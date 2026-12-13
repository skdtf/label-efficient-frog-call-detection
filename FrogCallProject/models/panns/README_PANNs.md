# PANNs CNN10 + linear classifier (P3: Yuna Ko)

Frozen PANNs CNN10 embeddings (AudioSet-pretrained) with a nine-output linear
classifier, trained at 10 / 25 / 100% budgets (91 / 228 / 912 recordings) for
seeds 42, 123, 2026, and evaluated with the team's shared evaluator.

## Results (shared evaluator, `p5_eval_v1_panns_final`, mean over 3 seeds)

| Budget | Recordings | Test macro AP | Test macro F1 |
|---|---|---|---|
| 10% | 91 | 0.568 ± 0.034 | 0.667 ± 0.020 |
| 25% | 228 | 0.731 ± 0.017 | 0.735 ± 0.003 |
| 100% | 912 | 0.837 ± 0.003 | 0.782 ± 0.004 |

Mean ± sample SD over the three seeds.

Thresholds were selected per species on each run's validation predictions
(grid 0.05 to 0.95) and applied unchanged to test. Each test run covers the
same 17,095 clips.

## Where things are

Code is in the GitHub repo
[skdtf/label-efficient-frog-call-detection](https://github.com/skdtf/label-efficient-frog-call-detection)
under `FrogCallProject/models/panns/`. Data, checkpoints and results are in the
shared Google Drive folder `cs_682_final_project/FrogCallProject/` (paths below).

| What | Location |
|---|---|
| Code (4 scripts + this README) | `FrogCallProject/models/panns/`: `extract_cnn10_features.py`, `train_panns_classifier.py`, `summarize_panns_results.py`, `time_selected_fit.py` |
| Manifest used | `FrogCallProject/data/manifest_fixed.csv` |
| Species order | `FrogCallProject/data/species.json` (frog_A = SPHSUR ... frog_I = LEPPOD) |
| Budget lists | `FrogCallProject/data/budget_audio_files.csv` |
| CNN10 checkpoint | `FrogCallProject/models/panns/Cnn10_mAP=0.380.pth` |
| Cached embeddings + extraction settings/runtime | `FrogCallProject/features/features_cnn10/` |
| 9 trained runs (checkpoints, predictions) | `FrogCallProject/results/panns_runs/{10,25,100}pct_seed{42,123,2026}/` |
| Run summary (settings, val scores, runtime) | `FrogCallProject/results/panns_runs/experiment_records_panns.csv` |
| Official val + test evaluation | `FrogCallProject/results/shared_evaluation/p5_eval_v1_panns_final/panns/` |

Each run folder contains `classifier.pt` (weights, feature mean/std, selected
lr / weight decay / epoch), `predictions.csv` (val and test clips, continuous
`score_<species>` columns), `metrics.json` and `runtime.json`.

## Method

**Embeddings (step 14).** Official CNN10 from
[qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn)
(`pytorch/models.py`, imported unchanged) with the AudioSet checkpoint
`Cnn10_mAP=0.380.pth` (md5 `bfb1f1f9968938fa8ef4012b8471f5f6`). Audio is loaded
with librosa at 32 kHz mono, zero-padded or trimmed to 3 s (96,000 samples).
The encoder is frozen (eval mode, `requires_grad=False`, no SpecAugment or
mixup). We save the official 512-d `embedding` output (`emb_fc1`) for all
51,069 clips once; every run reuses the cache. Settings are recorded in
`features_cnn10/cnn10_preprocessing.json`.

**Classifier (step 15).** `nn.Linear(512, 9)` with sigmoid outputs and
`BCEWithLogitsLoss` (pos_weight = negatives / positives, clipped to [1, 50]),
AdamW, batch 256. Features are standardized with the mean and std of that
run's training subset only. Grid: lr {1e-3, 1e-2} x weight decay {0, 1e-4, 1e-2};
up to 300 epochs with early stopping (patience 25) on validation macro AP. The
configuration and epoch with the best validation macro AP are kept. Training
clips are the budget-file clips with `split == train`; validation (5,075 clips)
and test (17,095 clips) are fixed.

## Runtime (Tesla T4)

| Field | Value |
|---|---|
| Feature extraction (one time, shared by all 9 runs) | 4,449 s (1:14:09), I/O-bound reading audio from Drive |
| Tuning (all 6 configs) per run | 9.3 to 17.7 s (10%), 14.7 to 16.5 s (25%), 45.5 to 52.8 s (100%; mean 49.4 s) |
| Train, selected config only | 0.1 to 0.5 s (10%), 1.1 to 1.5 s (25%), 3.96 / 5.07 / 5.83 s (100%; mean 4.95 s, the poster's "5 s") |
| Inference per run | about 0.003 s (val), 0.009 s (test) |

Tuning time was recorded by `train_panns_classifier.py` during training
(`runtime.json`, `grid_search_train_s`). Train and inference times were
measured afterwards, on 2026-11-30 on the same T4, by re-training each selected
configuration (same lr, weight decay, seed and best epoch, no per-epoch
validation passes) and re-running the saved classifiers, after one warm-up
pass. That code is `time_selected_fit.py`. Exact values per run are the
`train_seconds`, `validation_inference_seconds` and `test_inference_seconds`
fields in the shared evaluation `results.csv` files. Re-running the timing in
another session gave values within about a second (e.g. 5.4 / 6.6 / 4.5 s at
100%), so treat them as approximate.

## How to reproduce (Colab, T4 GPU)

```python
from google.colab import drive; drive.mount('/content/drive')
PROJECT = "/content/drive/MyDrive/cs_682_final_project/FrogCallProject"
SCRIPTS = f"{PROJECT}/models/panns"
FEATS = f"{PROJECT}/features/features_cnn10"            # cached embeddings (skip step 2 to reuse)
OUT = "/content/drive/MyDrive/<your folder>/panns"      # your own working folder for new outputs
TEAM_DATA = "/content/drive/MyDrive/cs_682_final_project/FrogCallProject/data"
CKPT = f"{SCRIPTS}/Cnn10_mAP=0.380.pth"
```

1. **Get the PANNs code and checkpoint**
   ```python
   %cd /content
   ![ -d audioset_tagging_cnn ] || git clone -q https://github.com/qiuqiangkong/audioset_tagging_cnn
   !pip -q install torchlibrosa
   # checkpoint is already in models/panns; download only if missing
   ![ -f "{CKPT}" ] || wget -q -O "{CKPT}" "https://zenodo.org/records/3987831/files/Cnn10_mAP%3D0.380.pth?download=1"
   ```
2. **Extract embeddings** (about 75 min; skip this and use `FEATS` to reuse the cache). Test first with `--limit 20 --save-audioset`;
   the AudioSet tags in `sanity_top_audioset_labels.csv` should show Frog,
   Cricket, Insect, etc., and `failed loads` must be 0.
   ```python
   !python {SCRIPTS}/extract_cnn10_features.py \
       --manifest "{TEAM_DATA}/manifest_fixed.csv" --species-json "{TEAM_DATA}/species.json" \
       --checkpoint "{CKPT}" --panns-repo /content/audioset_tagging_cnn \
       --out "{OUT}/features_cnn10" --num-workers 4
   ```
3. **Train the 9 runs** (a few minutes; use `{OUT}/features_cnn10` instead of `FEATS` if you re-extracted)
   ```python
   !python {SCRIPTS}/train_panns_classifier.py \
       --features "{FEATS}/cnn10_features.npz" \
       --budget-file "{TEAM_DATA}/budget_audio_files.csv" \
       --out "{OUT}/panns_runs"
   ```
4. **Shared evaluator input.** The official runs are already in
   `FrogCallProject/results/panns_runs/`, where the shared evaluator looks for
   them. Do not overwrite that folder when reproducing; keep new runs in `OUT`.
5. **Timing (optional).** Re-measure the selected-config fit and inference
   times; writes one row per run.
   ```python
   !python {SCRIPTS}/time_selected_fit.py \
       --runs "{PROJECT}/results/panns_runs" --features "{FEATS}/cnn10_features.npz" \
       --budget-file "{TEAM_DATA}/budget_audio_files.csv" --out "{OUT}/panns_timing.csv"
   ```
6. **Shared evaluation.** In a copy of `P5_Shared_Evaluation.ipynb`, set
   `MODEL = 'panns'`, `RUN_ALL_BUDGETS = True`, `SCORE_TEST = True` and a new
   `EVALUATION_VERSION`, comment out `RUNTIME_BY_RUN = {}`, fill
   `RUNTIME_BY_RUN` with the extraction time, each run's `tuning_seconds`
   from `runtime.json`, and the timing values from step 5, then run the input
   check and evaluation cells. The evaluator reads `predictions.csv` with
   `layout='panns'` and joins on `clip_id`.

`summarize_panns_results.py --runs <runs> --split val` makes development
tables and plots from validation results only.

## Notes and limitations

- **Settings and test exposure.** All PANNs settings were fixed when the nine
  runs were trained on 2026-11-14. The training script also printed test
  metrics then, so test results were seen on that date, but no setting was
  changed afterward.
- `panns_runs/summary.csv`, `summary_by_budget.csv` and `summary_report/`
  are provisional: their F1 uses my original threshold grid (0.02 steps).
  Use the shared evaluation results for F1. AP is identical either way.
- The team manifest originally pointed to non-existent `SAMPLE_xxxxx.wav`
  files. `manifest_fixed.csv` maps each clip to
  `audio/{site}/{fname}_{min_t}_{max_t}.wav` using AnuraSet `metadata.csv`;
  only `audio_path` changed (51,069 / 51,069 matched).
- Validation AP was higher than test AP (for example 0.876 vs 0.837 at 100%),
  with the largest gap for LEPLAT (0.89 vs 0.71), which suggests a shift
  between the validation and released test recordings.
