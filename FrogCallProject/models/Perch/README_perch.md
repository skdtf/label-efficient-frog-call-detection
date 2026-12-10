# P4: Perch 2.0 embeddings + linear classifier

Frozen **Perch 2.0** embeddings of every clip, with a **linear classifier** on top, trained for
**3 seeds x 3 budgets (10 / 25 / 100 %) = 9 runs**, nine species.

- **Code:** `perch2_pipeline.ipynb` (Colab), in `FrogCallProject/Models/Perch/`.
- **Inputs:** `manifest_fixed.csv`, `species.json` and `budget_audio_files.csv` in `FrogCallProject/Data/` (paths are set in the `#Config` cell).
- **Embedding cache:** `results/perch/features/perch2_embeddings.npy` (51,069 x 1536, same row order as the manifest).
- **Outputs:** `results/perch/` (predictions, run records, tables, figures). Shared-evaluator results: `FrogCallProject/shared_evaluation/perch/`.

## Where things are in the notebook

Cells are identified by the title comment on their first line.

| Step | Cell |
|---|---|
| Paths and settings (sample rate, padding, L2 grid, ...) | `#Config` |
| Load and validate manifest, species, budgets | `# Load + validate the data` |
| Preprocessing: 32 kHz mono, 1 s padding each end | `#Audio preprocessing` (`preprocess`) |
| **Embedding extraction** (Perch ONNX, 1536-d) | `#Download model + ONNX session`, `#Extract embeddings` |
| Cache the embeddings | `#Merge shards into one cached file` |
| **Classifier**: linear head, `fit_head` / `predict` | `#Linear-head trainer + validation metric` |
| Training clips for a seed and budget (`train_mask`) | `#Budgets from budget_audio_files.csv` |
| Run all 9 seed x budget runs, save predictions | `#Run the seeds x budgets experiment` |
| Shared evaluator (thresholds, val/test metrics) | last cell, `# Dry-run shared evaluator ...` |

## Preprocessing

Each 3 s clip becomes the 5 s window Perch expects (`preprocess`):

1. Average channels to **mono**.
2. Resample to **32 kHz** (polyphase) if needed.
3. Trim or zero-pad to exactly 3 s.
4. Add **1 s of silence at each end** (1 + 3 + 1 = 5 s, 160,000 samples).
5. Subtract the mean and scale the peak to 0.25.

## Example run: seed 42, budget 100 %

**To run it:** open the notebook in Colab, select a GPU runtime, and Run all. Embedding extraction and any run whose output
already exists are skipped, so re-running does not overwrite finished work.

**What happens for this run**

1. `train_mask(42, 100)` selects the training clips: every train recording listed in `budget_audio_files.csv` for seed 42, budget 100 %.
2. For each L2 value in `L2_GRID`, `fit_head` trains `nn.Linear(1536, 9)` + sigmoid on the cached embeddings
   (standardized with this run's training statistics, BCE + L2, Adam) and stops early on **validation macro AP**.
3. The L2 with the best validation macro AP is kept. The head scores every validation and test clip.
4. Files written:
   - `results/perch/predictions/perch2_seed42_100pct_val.csv` and `..._test.csv`: `clip_id` + one score per species
   - `results/perch/runs/perch2_seed42_100pct.json`: selected L2 and epoch, validation macro AP, runtimes
   - `..._head.pt` (weights and scaler) and `..._curve.csv` (training curve)
5. The last cell scores the nine runs with the shared evaluator and writes `perch_run_index.csv`.

**What to check:** `perch2_seed42_100pct.json` should show a validation macro AP of about **0.9438**.

## PHYCUV test example

One true PHYCUV clip from the **test** split, produced by the "PHYCUV test example" cell
(set `RUN_PHYCUV_EXAMPLE = True`). Output folder: `results/perch/example_phycuv_test/`.

| Field | Value |
|---|---|
| clip_id | `<fill in from example.json>` |
| Species / true label | PHYCUV (`frog_G`) = **1** |
| Split | test |
| Seed / budget | **42 / 100 %** |
| Recording, window | `<fill in from example.json>` |

| File | Contents |
|---|---|
| `<clip_id>` (a `.wav`) | the original audio clip, named by `clip_id` |
| `<clip_id stem>_perch_input_32k_5s.wav` | the exact 5 s, 32 kHz window fed to Perch |
| `<clip_id stem>_spectrogram.png` | spectrogram of the clip and of the Perch input, padding marked |
| `<clip_id stem>_predictions_all_models.csv` | this clip, all nine species, every model: score, threshold, predicted label, run_id |
| `example.json` | clip_id, true label, seed, budget, recording, start/end seconds, run IDs |

**Matching the clip to the four models' predictions**

1. The join key is `clip_id`. It is **not** the audio file name (the file is `<recording>_<start>_<end>.wav`); look up the clip's row in `manifest_fixed.csv` to get from one to the other.
2. For each model, open `FrogCallProject/shared_evaluation/<model>/<run_id>/test_predictions.csv` (the run folder ending in `seed42_budget100`),
   take the row with this `clip_id`, and read column `frog_G`. That folder's `thresholds.json` holds the threshold for `frog_G`; predicted present means `score >= threshold`.
3. `<clip_id stem>_predictions_all_models.csv` already has this join done for all nine species.

| frog_A | frog_B | frog_C | frog_D | frog_E | frog_F | frog_G | frog_H | frog_I |
|---|---|---|---|---|---|---|---|---|
| SPHSUR | BOABIS | DENMIN | PHYALB | BOAALB | BOAFAB | **PHYCUV** | LEPLAT | LEPPOD |
