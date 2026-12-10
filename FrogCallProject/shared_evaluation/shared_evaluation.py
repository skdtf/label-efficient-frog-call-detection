"""Shared nine-species evaluation. No training, inference, or audio access required."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

VERSION = '1.0'
LABEL_COLS = [f'frog_{c}' for c in 'ABCDEFGHI']
THRESHOLD_GRID = np.arange(5, 100, 5) / 100


def read_frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value, dtype={'clip_id': str}, float_precision='round_trip')


def digest_frame(frame):
    text = frame.sort_values('clip_id').to_csv(index=False, float_format='%.17g')
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def export_predictions(path, clip_ids, probabilities, source_columns):
    """Pass column names in the ACTUAL order of probabilities, never an assumed order."""
    if len(source_columns) != 9 or set(source_columns) != set(LABEL_COLS):
        raise ValueError('Export requires exactly frog_A through frog_I; do not drop species.')
    scores = np.asarray(probabilities, dtype=float)
    if scores.shape != (len(clip_ids), 9):
        raise ValueError('Expected probabilities with shape (number of clip IDs, 9).')
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Export probabilities in [0,1], not logits or invalid values.')
    frame = pd.DataFrame(scores, columns=source_columns)[LABEL_COLS]
    frame.insert(0, 'clip_id', list(clip_ids))
    if frame.clip_id.isna().any() or frame.clip_id.duplicated().any():
        raise ValueError('Clip IDs must be present and unique.')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


class SharedEvaluator:
    def __init__(self, manifest, species):
        self.manifest = read_frame(manifest)
        spec = json.loads(Path(species).read_text()) if isinstance(species, (str, Path)) else species
        self.species = list(spec['species'] if isinstance(spec, dict) else spec)
        if len(self.species) != 9 or len(set(self.species)) != 9:
            raise ValueError('Expected nine distinct species in frog_A through frog_I order.')
        required = ['clip_id', 'recording_id', 'split'] + LABEL_COLS
        m = self.manifest
        if not set(required).issubset(m.columns) or m.columns.duplicated().any():
            raise ValueError('Missing or duplicated manifest columns.')
        if m[required].isna().any().any() or m.clip_id.duplicated().any():
            raise ValueError('Missing manifest values or duplicate clip IDs.')
        m['clip_id'] = m.clip_id.astype(str)
        m['recording_id'] = m.recording_id.astype(str)
        if m.clip_id.duplicated().any() or m.clip_id.str.strip().eq('').any():
            raise ValueError('Invalid clip IDs.')
        if set(m.split) != {'train', 'val', 'test'}:
            raise ValueError('Manifest must contain train, val, and test.')
        if not m[LABEL_COLS].isin([0, 1]).all().all():
            raise ValueError('Labels must be binary, with no missing labels.')
        m[LABEL_COLS] = m[LABEL_COLS].astype(int)
        if m.groupby('recording_id').split.nunique().gt(1).any():
            raise ValueError('Original recordings overlap across splits.')
        self.manifest_sha256 = digest_frame(m[required])

    def load_predictions(self, predictions, split, layout='frog'):
        """Normalize existing exports; split mixed PANNs files explicitly.

        layout: frog (MFCC/CNN), species (Perch), panns (score_<species>).
        Labels always come from the manifest. Embedded PANNs labels are checked.
        """
        if split not in ('val', 'test'):
            raise ValueError('Evaluation split must be val or test.')
        p = read_frame(predictions)
        if p.columns.duplicated().any() or 'clip_id' not in p:
            raise ValueError('Invalid prediction header.')
        if p.clip_id.isna().any():
            raise ValueError('Missing prediction clip IDs.')
        p['clip_id'] = p.clip_id.astype(str)
        if p.clip_id.duplicated().any():
            raise ValueError('Duplicate prediction clip IDs.')
        if 'split' in p:
            known = self.manifest.set_index('clip_id').split
            actual = p.clip_id.map(known)
            if actual.isna().any() or not np.array_equal(actual.to_numpy(), p.split.to_numpy()):
                raise ValueError('Prediction split tags disagree with manifest.')
            p = p.loc[p.split == split].copy()
        expected = self.manifest.loc[self.manifest.split == split].sort_values('clip_id')
        missing = set(expected.clip_id) - set(p.clip_id)
        extra = set(p.clip_id) - set(expected.clip_id)
        if missing or extra:
            raise ValueError(f'{split} clip mismatch: {len(missing)} missing, {len(extra)} unexpected.')
        source = {'frog': LABEL_COLS, 'species': self.species,
                  'panns': ['score_' + s for s in self.species]}.get(layout)
        if source is None or not set(source).issubset(p.columns):
            raise ValueError('Wrong layout or missing species scores. Never fill missing scores with zero.')
        if layout != 'panns' and set(p.columns) != {'clip_id', 'split', *source} and set(p.columns) != {'clip_id', *source}:
            raise ValueError('Unexpected prediction columns; use the documented schema.')
        p = p.set_index('clip_id').loc[expected.clip_id].reset_index()
        scores = p[source].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError('Expected finite probabilities between 0 and 1.')
        if layout == 'panns':
            for col, species in zip(LABEL_COLS, self.species):
                embedded = 'label_' + species
                if embedded in p and not np.array_equal(p[embedded].to_numpy(), expected[col].to_numpy()):
                    raise ValueError('Embedded PANNs labels disagree with manifest.')
        result = pd.DataFrame(scores, columns=LABEL_COLS)
        result.insert(0, 'clip_id', expected.clip_id.to_numpy())
        return result

    def fit_thresholds(self, val_predictions, run_id):
        """Only accepts the complete validation split, in canonical format."""
        p = self.load_predictions(val_predictions, 'val')
        y = self.manifest.set_index('clip_id').loc[p.clip_id, LABEL_COLS].to_numpy(dtype=int)
        positives = y.sum(axis=0)
        if ((positives == 0) | (positives == len(y))).any():
            raise ValueError('Validation requires positive and negative examples for all nine species.')
        scores = p[LABEL_COLS].to_numpy()
        thresholds = []
        for j in range(9):
            values = [f1_score(y[:, j], scores[:, j] >= t, zero_division=0) for t in THRESHOLD_GRID]
            thresholds.append(float(THRESHOLD_GRID[int(np.argmax(values))]))
        return {'evaluator_version': VERSION, 'run_id': run_id, 'selected_on': 'val',
                'manifest_sha256': self.manifest_sha256, 'species_order': self.species,
                'label_columns': LABEL_COLS, 'grid': THRESHOLD_GRID.tolist(),
                'tie_break': 'lowest_threshold', 'comparison': 'score >= threshold',
                'validation_predictions_sha256': digest_frame(p),
                'thresholds': dict(zip(LABEL_COLS, thresholds))}

    def evaluate(self, predictions, split, thresholds, run_id):
        """Apply existing thresholds; never optimize them on test labels."""
        p = self.load_predictions(predictions, split)
        if (thresholds.get('selected_on') != 'val' or thresholds.get('run_id') != run_id
            or thresholds.get('manifest_sha256') != self.manifest_sha256
            or thresholds.get('species_order') != self.species
            or thresholds.get('label_columns') != LABEL_COLS
            or thresholds.get('evaluator_version') != VERSION):
            raise ValueError('Thresholds belong to a different run, species mapping, or dataset.')
        if split == 'val' and thresholds['validation_predictions_sha256'] != digest_frame(p):
            raise ValueError('Validation predictions changed after threshold selection.')
        if set(thresholds['thresholds']) != set(LABEL_COLS):
            raise ValueError('Expected one threshold for each species.')
        ts = np.array([thresholds['thresholds'][c] for c in LABEL_COLS], dtype=float)
        if not np.isfinite(ts).all() or ((ts < 0) | (ts > 1)).any():
            raise ValueError('Invalid thresholds.')
        truth = self.manifest.set_index('clip_id').loc[p.clip_id]
        y = truth[LABEL_COLS].to_numpy(dtype=int)
        scores = p[LABEL_COLS].to_numpy()
        predicted = scores >= ts
        precision, recall, f1, support = precision_recall_fscore_support(y, predicted, average=None, zero_division=0)
        rows, warnings = [], []
        for j, (col, species) in enumerate(zip(LABEL_COLS, self.species)):
            pos = int(support[j])
            ap = float(average_precision_score(y[:, j], scores[:, j])) if pos else None
            if pos == 0:
                warnings.append(f'{species}: no positives; AP undefined. Fixed-nine macro AP is null.')
            if pos == len(y):
                warnings.append(f'{species}: no negatives; AP is uninformative.')
            if np.unique(scores[:, j]).size == 1:
                warnings.append(f'{species}: constant prediction scores; verify model export.')
            rows.append({'column': col, 'species': species, 'average_precision': ap,
                         'precision': float(precision[j]), 'recall': float(recall[j]), 'f1': float(f1[j]),
                         'threshold': float(ts[j]), 'positive_clips': pos, 'negative_clips': len(y) - pos,
                         'positive_recordings': int(truth.loc[y[:, j] == 1, 'recording_id'].nunique()),
                         'predicted_positive_clips': int(predicted[:, j].sum())})
        aps = [r['average_precision'] for r in rows]
        summary = {'split': split, 'eval_clips': len(y), 'eval_recordings': int(truth.recording_id.nunique()),
                   'macro_ap': float(np.mean(aps)) if all(x is not None for x in aps) else None,
                   'macro_f1': float(f1.mean()), 'ap_defined_species': sum(x is not None for x in aps),
                   'num_species': 9, 'warnings': warnings,
                   'f1_role': 'validation_tuned' if split == 'val' else 'held_out_fixed_thresholds'}
        return summary, pd.DataFrame(rows)

    def evaluate_run(self, val_predictions, *, model, seed, budget_percent, run_id,
                     output_dir, val_layout='frog', test_predictions=None,
                     test_layout='frog', runtime=None):
        """Single entry point for all models. Separate directory for every run."""
        if budget_percent not in (10, 25, 100) or not isinstance(seed, (int, np.integer)):
            raise ValueError('Expected budget 10/25/100 and integer seed.')
        if not model or not run_id:
            raise ValueError('Model and unique run_id are required.')
        out = Path(output_dir)
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Output directory is nonempty. Choose a new evaluation version.')
        val = self.load_predictions(val_predictions, 'val', val_layout)
        thresholds = self.fit_thresholds(val, run_id)
        evaluated = [('val', val, *self.evaluate(val, 'val', thresholds, run_id))]
        if test_predictions is not None:
            test = self.load_predictions(test_predictions, 'test', test_layout)
            evaluated.append(('test', test, *self.evaluate(test, 'test', thresholds, run_id)))
        runtime_fields = ['feature_extraction_seconds', 'train_seconds', 'tuning_seconds',
                          'validation_inference_seconds', 'test_inference_seconds', 'device']
        timing = {key: None for key in runtime_fields}
        if runtime:
            if set(runtime) - set(timing):
                raise ValueError('Unknown runtime fields.')
            timing.update(runtime)
        for key, value in timing.items():
            if key != 'device' and value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError('Runtime must be nonnegative seconds or null if unknown.')
        meta = {'evaluator_version': VERSION, 'run_id': run_id, 'model': model,
                'seed': int(seed), 'budget_percent': budget_percent,
                'manifest_sha256': self.manifest_sha256, 'species_order': self.species,
                'python_version': platform.python_version(), 'sklearn_version': sklearn.__version__, **timing}
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / 'thresholds.json', thresholds)
        records = []
        for split, frame, summary, table in evaluated:
            frame.to_csv(out / f'{split}_predictions.csv', index=False)
            record = {**meta, **summary, 'predictions_sha256': digest_frame(frame)}
            write_json(out / f'{split}_metrics.json', {**record, 'per_species': table.to_dict('records')})
            for key in ('run_id', 'model', 'seed', 'budget_percent'):
                table[key] = meta[key]
            table['split'] = split
            table.to_csv(out / f'{split}_per_species.csv', index=False)
            records.append(record)
        result = pd.DataFrame(records)
        result.drop(columns=['species_order', 'warnings']).to_csv(out / 'results.csv', index=False)
        return result
