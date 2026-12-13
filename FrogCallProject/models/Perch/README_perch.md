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

The automatic selection rule chooses the test clip with the highest Perch score among the 209 clips labeled only with PHYCUV. At seed 42 and the full training budget this gives **SAMPLE_29788.wav**, site INCT41, recording `INCT41_20200207_220000`, seconds 36–39. The true label for PHYCUV (`frog_G`) is 1. Perch scored 0.99996626 against a validation threshold of 0.25.

[Four model scores and thresholds](../../../Frog_Project_Audit/test_example_PHYCUV.csv) · [All nine species](../../../Frog_Project_Audit/test_example_all_species.csv)

Run `python Frog_Project_Audit/verify_results.py` from the repository root to rebuild the comparison. It looks up the manifest by clip ID, handles each model’s score format, and refits cutoffs on validation. The notebook also has an optional audio and spectrogram export cell that expects the original audio and per-model evaluator directories.

| frog_A | frog_B | frog_C | frog_D | frog_E | frog_F | frog_G | frog_H | frog_I |
|---|---|---|---|---|---|---|---|---|
| SPHSUR | BOABIS | DENMIN | PHYALB | BOAALB | BOAFAB | **PHYCUV** | LEPLAT | LEPPOD |
