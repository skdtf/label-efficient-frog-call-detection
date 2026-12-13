# Detecting frog calls with fewer labels

**UMass Amherst · CS 682 Neural Networks · Fall 2026**

[Research poster](Frog_Project_Audit/poster.pdf) · [One-page results](Frog_Project_Audit/results_at_a_glance.pdf) · [36 test runs](Frog_Project_Audit/test_runs.csv) · [Reproduce the evaluation](#reproduce-the-evaluation)

Experts listening to field recordings often hear several frog species at once. How many recordings must they label before a detector can rank short clips reliably?

On nine AnuraSet species, **Perch 2.0 with 91 training recordings scored 0.878 macro AP**. A CNN trained from scratch with all 912 scored **0.852**. Both models also used 162 labeled validation recordings. Including validation, that is **253 versus 1,074 labeled recordings**, a reduction of **76.4%** on this split.

![Held-out macro AP for four classifiers at 91, 228 and 912 training recordings. Error bars show one sample standard deviation across three seeds.](Frog_Project_Audit/learning_curve.png)

## Results

Each cell shows **macro AP / macro F1**, averaged over seeds 42, 123 and 2026. All 36 runs used the same 17,095 test clips from 538 recordings.

| Method | 91 recordings | 228 recordings | 912 recordings |
| :- | -: | -: | -: |
| MFCC + logistic regression | 0.707 / 0.665 | 0.764 / 0.710 | 0.809 / 0.742 |
| Scratch CNN | 0.650 / 0.624 | 0.741 / 0.684 | 0.852 / 0.771 |
| Frozen PANNs CNN10 + linear head | 0.568 / 0.667 | 0.731 / 0.735 | 0.837 / 0.782 |
| **Frozen Perch 2.0 + linear head** | **0.878 / 0.816** | **0.906 / 0.847** | **0.925 / 0.870** |

Perch led on both metrics at every budget. The benefit varied by species. At full budget, AP for *Physalaemus cuvieri* rose from 0.414 with MFCC to 0.894 with Perch. For BOABIS both rounded to 0.922. With more labels, Perch's largest species-level gain was for *Leptodactylus latrans*, from 0.724 at 91 recordings to 0.911 at 912.

[Means and standard deviations](Frog_Project_Audit/Final_test_comparison.csv) · [Per-species scores and thresholds](Frog_Project_Audit/recomputed_species.csv) · [Validation and test scores](Frog_Project_Audit/all_runs.csv)

### Scratch CNN checkpoint selection

At the full budget (912 training recordings, seed 42), validation macro AP peaked at **0.878 in epoch 19** and fell to 0.865 in epoch 20. The selected checkpoint scored **0.853 on the test set** for this seed. The three-seed test mean was 0.852.

<details>
<summary>View the 20-epoch validation curve</summary>

![Scratch CNN validation macro AP by epoch, with epoch 19 selected](Frog_Project_Audit/scratch_cnn_validation_macro_ap.webp)

[Epoch log](FrogCallProject/results/cnn/logmel64_296e30b15687a225/seed42_budget100/history.csv) · [Figure caption](Frog_Project_Audit/scratch_cnn_validation_macro_ap.txt)

</details>

### One clip, four decisions

At site INCT41, the 36–39 second window of recording `INCT41_20200207_220000` has one annotated target, *Physalaemus cuvieri* (PHYCUV). All scores below use **seed 42 and 912 training recordings**.

| Model | True label | Score | Validation threshold | Decision |
| :- | -: | -: | -: | :- |
| MFCC + logistic regression | 1 | 0.04565 | 0.20 | Missed |
| Scratch CNN | 1 | 0.42458 | 0.60 | Missed |
| PANNs CNN10 | 1 | 0.99933 | 0.75 | Detected |
| Perch 2.0 | 1 | 0.99997 | 0.25 | Detected |

The Perch notebook's selection rule picks the highest Perch score among the 209 test clips labeled only with PHYCUV. This makes `SAMPLE_29788.wav` an example of a confident Perch detection. Use the full test table to compare model performance.

[Four-model comparison](Frog_Project_Audit/test_example_PHYCUV.csv) · [All nine labels](Frog_Project_Audit/test_example_all_species.csv) · [Validation misses and false alarms](Frog_Project_Audit/Nithin_examples_PHYCUV.csv)

## Experimental design

We sampled 51,069 three-second windows from AnuraSet and grouped them by original recording. Adjacent windows can share two seconds of audio. Keeping each recording in a single partition prevents these overlapping windows from crossing splits.

| Partition | Recordings | Clips | Purpose |
| :- | -: | -: | :- |
| Train | 912 | 28,899 | Nested budgets of 91, 228 and 912 recordings |
| Validation | 162 | 5,075 | Model selection and species thresholds |
| Test | 538 | 17,095 | Held-out comparison |

Within each seed, each larger budget contains the previous budget and every sampled clip from the selected recordings. All four sites appear in each partition. The results quantify labeled recordings at these sites. Estimating annotation hours or performance at unseen sites would require further measurements.

**Macro average precision** is the primary metric. For each species, we rank continuous clip scores and sum precision weighted by each increase in recall. We average the nine APs equally.

**Macro F1** measures detection quality. For each species and run, the shared evaluator tries 19 validation cutoffs from 0.05 to 0.95 in steps of 0.05. The lowest cutoff wins an F1 tie. A score at or above the chosen cutoff counts as present. We freeze the cutoffs for test and average the nine F1 scores. The shared grid also applies to PANNs, whose standalone training script uses a finer grid.

## Reproduce the evaluation

The repository includes the prediction scores needed to check the published results. The audit runs on CPU using NumPy, pandas and scikit-learn. Matplotlib renders the figure.

```bash
git clone https://github.com/skdtf/label-efficient-frog-call-detection.git
cd label-efficient-frog-call-detection
python -m pip install numpy pandas scikit-learn matplotlib
python -m unittest discover -s FrogCallProject/shared_evaluation
python Frog_Project_Audit/verify_results.py
python Frog_Project_Audit/plot_learning_curve.py
```

The [audit script](Frog_Project_Audit/verify_results.py) checks the splits and nested budgets, joins predictions by clip ID, refits thresholds on validation and compares every metric against the archived tables. A successful run verifies **36 test runs, 17,095 identical clip IDs, 538 recordings and 648 validation/test species rows**. It regenerates the test table and both test example files. The last command redraws the learning curve.

<details>
<summary>Where the scores come from</summary>

- The [fixed manifest](FrogCallProject/data/manifest_fixed.csv) supplies binary labels. [Species order](FrogCallProject/data/species.json) maps the nine score columns from `frog_A` to `frog_I`.
- [MFCC validation scores](FrogCallProject/results/mfcc) are paired with [test probabilities](Frog_Project_Audit/mfcc_test_scores.npz) regenerated from the saved scalers, logistic classifiers and cached features. Replaying each model on validation matched the archived probabilities to within 1e-15.
- [CNN](FrogCallProject/shared_evaluation/cnn) and [Perch](FrogCallProject/shared_evaluation/perch) have separate validation and test exports. [PANNs](FrogCallProject/results/panns_runs) stores both partitions together. The evaluator checks the split tags and uses the continuous score columns.
- Each test row contains a SHA-256 digest of the sorted clip IDs joined by newline characters. The evaluator also checks the IDs directly against the manifest.

</details>

## Training and compute

For training, start with the [AnuraSet release](https://zenodo.org/records/8342596) and the [data preparation notebook](final%20project%20cs682.ipynb). Set the audio paths for your machine, preserving the site directory and WAV filename in the fixed manifest. Use the [recording splits](FrogCallProject/data/splits) and [budget lists](FrogCallProject/data/budgets) supplied here. The original Colab notebooks use the team's Drive paths. Perch uses the combined `budget_audio_files.csv` produced by the data notebook.

| Pipeline | Representation | Extract once | Selected fit | Full search |
| :- | :- | -: | -: | -: |
| [MFCC + LR](MFCC.ipynb) | Mean and SD of 40 coefficients, nine logistic regressions | 4.52 h | Unreported | Unreported |
| [Scratch CNN](CNN.ipynb) | 64 log-mel bins, three convolutional blocks, global pooling | 4.42 h | 305.25 s | Unreported |
| [PANNs CNN10](FrogCallProject/models/panns) | Frozen 512-dimensional embedding, linear head | 1.24 h | Unverified | 49.40 s |
| [Perch 2.0](FrogCallProject/models/Perch/perch2_pipeline.ipynb) | 32 kHz mono, one second of padding on each side, frozen 1,536-dimensional embedding | 0.49 h | 16.57 s | 65.85 s |

Fitting and search times are per-seed means at 912 training recordings. Search includes the selected fit. Hardware and audio access differed by pipeline. The PANNs logs support the six-configuration search total. The poster's separate five-second fit awaits confirmation.

[Compute records](Frog_Project_Audit/compute_full_budget.csv) · [All budgets](Frog_Project_Audit/Compute_cost.csv) · [Shared evaluator](FrogCallProject/shared_evaluation/shared_evaluation.py)

## Contributors

| Contributor | Responsibility |
| :- | :- |
| Yuntian Hu | Data preparation, recording splits, label budgets and MFCC baseline |
| Abdullah Nawaz | Spectrograms and scratch CNN |
| Yuna Ko | PANNs CNN10 extraction and linear classifier |
| Nithin Jeyanthinathan | Perch 2.0 extraction and linear classifier |
| Srijan Kumar Dubey | Shared evaluation, results audit, analysis and poster integration |
