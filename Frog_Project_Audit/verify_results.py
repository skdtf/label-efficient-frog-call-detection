"""Recompute the nine-species benchmark from saved scores, without audio or training."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "FrogCallProject"
SHARED = PROJECT / "shared_evaluation"
sys.path.insert(0, str(SHARED))
from shared_evaluation import LABEL_COLS, SharedEvaluator

MODELS = ("mfcc", "cnn", "panns", "perch")
BUDGETS = {10: 91, 25: 228, 100: 912}
SEEDS = (42, 123, 2026)
KEY = ["model", "budget_percent", "seed"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_design(manifest):
    """Compare recording lists and each nested budget against the fixed manifest."""
    for split, clips, count in [("train", 28899, 912), ("val", 5075, 162), ("test", 17095, 538)]:
        rows = manifest[manifest.split == split]
        listed = pd.read_csv(PROJECT / f"data/splits/{split}_recordings.csv").recording_id
        check(len(rows) == clips and listed.is_unique and len(listed) == count
              and set(listed) == set(rows.recording_id), f"Split mismatch: {split}")
    train = manifest[manifest.split == "train"].set_index("clip_id")
    for seed in SEEDS:
        previous = set()
        for pct, count in BUDGETS.items():
            name = f"train_seed{seed}_budget{pct}_clips.csv"
            subset = pd.read_csv(PROJECT / "data/budgets" / name).set_index("clip_id", verify_integrity=True)
            ids = set(subset.recording_id)
            check(len(ids) == count and previous < ids and ids <= set(train.recording_id), name)
            check(subset.seed.eq(seed).all() and subset.budget_percent.eq(pct).all(), name)
            columns = ["recording_id", "split", *LABEL_COLS]
            expected = train.loc[train.recording_id.isin(ids), columns]
            pd.testing.assert_frame_equal(subset[columns].sort_index(), expected.sort_index())
            previous = ids


def scores(evaluator, archive, model, pct, seed):
    tag = f"seed{seed}_budget{pct}"
    if model == "mfcc":
        check(archive["label_columns"].tolist() == LABEL_COLS, "Wrong MFCC column order")
        frame = pd.DataFrame(archive[tag], columns=LABEL_COLS)
        frame.insert(0, "clip_id", archive["clip_id"])
        return (evaluator.load_predictions(PROJECT / f"results/mfcc/{tag}_val_predictions.csv", "val"),
                evaluator.load_predictions(frame, "test"))
    if model == "panns":
        source = PROJECT / f"results/panns_runs/{pct}pct_seed{seed}/predictions.csv"
        return tuple(evaluator.load_predictions(source, split, "panns") for split in ("val", "test"))
    folder, = (SHARED / model).glob(f"*_{model}_{tag}")
    return tuple(evaluator.load_predictions(folder / f"{split}_predictions.csv", split)
                 for split in ("val", "test"))


def example_rows(evaluator, selected):
    """Apply the Perch notebook's automatic rule at seed 42 and the full budget."""
    m = evaluator.manifest.set_index("clip_id")
    pool = m[(m.split == "test") & (m.frog_G == 1) & (m[LABEL_COLS].sum(axis=1) == 1)]
    chosen = selected["perch"][0].loc[pool.index, "frog_G"].idxmax()
    row = m.loc[chosen]
    out = []
    for col, species in zip(LABEL_COLS, evaluator.species):
        for model, (test, thresholds) in selected.items():
            score = test.at[chosen, col]
            threshold = thresholds[col]
            out.append({"clip_id": chosen, "recording_id": row.recording_id,
                        "audio_file": Path(row.audio_path).name, "split": "test",
                        "seed": 42, "budget_percent": 100, "species": species,
                        "true_label": row[col], "model": model, "score": score,
                        "validation_threshold": threshold, "predicted_label": int(score >= threshold)})
    return pd.DataFrame(out)


def main():
    ev = SharedEvaluator(PROJECT / "data/manifest_fixed.csv", PROJECT / "data/species.json")
    check_design(ev.manifest)
    reference = pd.read_csv(HERE / "all_runs.csv").set_index(KEY + ["split"], verify_integrity=True)
    species = pd.read_csv(HERE / "recomputed_species.csv").set_index(
        ["model", "b", "seed", "s", "column"], verify_integrity=True).sort_index()
    check(len(reference) == 72 and len(species) == 648, "Incomplete reference tables")
    rows, selected = [], {}
    with np.load(HERE / "mfcc_test_scores.npz", allow_pickle=False) as archive:
        for model, pct, seed in product(MODELS, BUDGETS, SEEDS):
            key = (model, pct, seed)
            run = f"{model}_seed{seed}_budget{pct}"
            val, test = scores(ev, archive, *key)
            thresholds = ev.fit_thresholds(val, run)
            for split, frame in (("val", val), ("test", test)):
                metrics, per_species = ev.evaluate(frame, split, thresholds, run)
                ref = reference.loc[(*key, split)]
                np.testing.assert_allclose([metrics["macro_ap"], metrics["macro_f1"]],
                                           ref[["macro_ap", "macro_f1"]].to_numpy(float),
                                           rtol=0, atol=1e-10, err_msg=run)
                old = species.loc[(*key, split)].loc[LABEL_COLS]
                pd.testing.assert_frame_equal(per_species.set_index("column"), old,
                                              atol=1e-10, rtol=0, obj=run)
            # load_predictions has already rejected duplicate, missing and extra IDs.
            digest = sha256("\n".join(sorted(test.clip_id)).encode("utf-8")).hexdigest()
            rows.append(dict(model=model, budget_percent=pct, seed=seed, split="test",
                             training_recordings=BUDGETS[pct], validation_recordings=162,
                             test_recordings=metrics["eval_recordings"], test_clips=len(test),
                             macro_ap=metrics["macro_ap"], macro_f1=metrics["macro_f1"],
                             test_clip_ids_sha256=digest))
            if seed == 42 and pct == 100:
                selected[model] = (test.set_index("clip_id"), thresholds["thresholds"])
    runs = pd.DataFrame(rows)
    check(len(runs) == 36 and not runs.duplicated(KEY).any(), "Run matrix mismatch")
    check(runs.test_clip_ids_sha256.nunique() == 1 and runs.test_clips.eq(17095).all(),
          "Test clip IDs differ")
    summary = runs.groupby(KEY[:2])[["macro_ap", "macro_f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    expected = pd.read_csv(HERE / "Final_test_comparison.csv").set_index(KEY[:2]).sort_index()
    np.testing.assert_allclose(summary, expected[summary.columns], rtol=0, atol=5.01e-7)
    example = example_rows(ev, selected)
    runs.to_csv(HERE / "test_runs.csv", index=False)
    example.to_csv(HERE / "test_example_all_species.csv", index=False)
    target = example[example.species == "PHYCUV"]
    target.to_csv(HERE / "test_example_PHYCUV.csv", index=False)
    print("Verified 36 test runs, 17,095 identical clip IDs, 538 recordings, and 648 species rows.")
    print(summary.to_string())
    print(target[["clip_id", "model", "true_label", "score", "validation_threshold", "predicted_label"]])


if __name__ == "__main__":
    main()
