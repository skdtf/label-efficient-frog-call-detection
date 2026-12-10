import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from shared_evaluation import SharedEvaluator, LABEL_COLS, export_predictions


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for split in ['train', 'val', 'test']:
            for i in range(4):
                rows.append({'clip_id': f'{split}{i}', 'recording_id': f'{split}r', 'split': split,
                             **{c: i % 2 for c in LABEL_COLS}})
        self.manifest = pd.DataFrame(rows)
        self.ev = SharedEvaluator(self.manifest, [f'species{i}' for i in range(9)])
        self.p = self.manifest[self.manifest.split == 'val'][['clip_id'] + LABEL_COLS].copy()
        self.p[LABEL_COLS] = self.p[LABEL_COLS] * .8 + .1
        self.t = self.ev.fit_thresholds(self.p, 'run1')

    def test_perfect_and_shuffle(self):
        summary, table = self.ev.evaluate(self.p.sample(frac=1, random_state=7), 'val', self.t, 'run1')
        self.assertEqual(summary['macro_ap'], 1)
        self.assertEqual(summary['macro_f1'], 1)
        self.assertTrue(table.precision.eq(1).all())

    def test_ap_uses_continuous_scores(self):
        p = self.p.copy()
        p[LABEL_COLS] = np.tile([.8, .9, .6, .7], (9, 1)).T
        t = self.ev.fit_thresholds(p, 'r')
        s, _ = self.ev.evaluate(p, 'val', t, 'r')
        self.assertAlmostEqual(s['macro_ap'], (1 + 2/3) / 2)

    def test_duplicate_missing_extra_rejected(self):
        extra = self.p.copy(); extra.loc[extra.index[0], 'clip_id'] = 'not_in_manifest'
        for p in [pd.concat([self.p, self.p.iloc[:1]]), self.p.iloc[:-1], extra]:
            with self.assertRaises(ValueError): self.ev.load_predictions(p, 'val')

    def test_missing_species_nan_logits_rejected(self):
        bad = self.p.copy(); bad.iloc[0, 1] = np.nan
        logits = self.p.copy(); logits.iloc[0, 1] = -2
        for p in [self.p.drop(columns='frog_I'), bad, logits]:
            with self.assertRaises(ValueError): self.ev.load_predictions(p, 'val')

    def test_cannot_fit_test_thresholds(self):
        test = self.p.copy(); test['clip_id'] = [f'test{i}' for i in range(4)]
        with self.assertRaises(ValueError): self.ev.fit_thresholds(test, 'r')

    def test_test_uses_fixed_thresholds(self):
        test = self.p.copy(); test['clip_id'] = [f'test{i}' for i in range(4)]
        test[LABEL_COLS] = 0
        before = dict(self.t['thresholds'])
        s, _ = self.ev.evaluate(test, 'test', self.t, 'run1')
        self.assertEqual(s['macro_f1'], 0)
        self.assertEqual(before, self.t['thresholds'])

    def test_wrong_run_or_manifest_rejected(self):
        with self.assertRaises(ValueError): self.ev.evaluate(self.p, 'val', self.t, 'other')
        m = self.manifest.copy(); m.loc[0, 'frog_A'] = 1
        other = SharedEvaluator(m, self.ev.species)
        with self.assertRaises(ValueError): other.evaluate(self.p, 'val', self.t, 'run1')

    def test_recording_leakage_rejected(self):
        m = self.manifest.copy(); m['recording_id'] = 'same'
        with self.assertRaises(ValueError): SharedEvaluator(m, self.ev.species)

    def test_absent_val_species_rejected(self):
        m = self.manifest.copy(); m.loc[m.split == 'val', 'frog_A'] = 0
        ev = SharedEvaluator(m, self.ev.species)
        with self.assertRaises(ValueError): ev.fit_thresholds(self.p, 'r')

    def test_absent_test_species_not_silently_dropped(self):
        m = self.manifest.copy(); m.loc[m.split == 'test', 'frog_A'] = 0
        ev = SharedEvaluator(m, self.ev.species)
        t = ev.fit_thresholds(self.p, 'r')
        test = self.p.copy(); test['clip_id'] = [f'test{i}' for i in range(4)]
        s, _ = ev.evaluate(test, 'test', t, 'r')
        self.assertIsNone(s['macro_ap']); self.assertEqual(s['ap_defined_species'], 8)

    def test_adapter_and_tie_rule(self):
        species = self.p.rename(columns=dict(zip(LABEL_COLS, self.ev.species)))
        pd.testing.assert_frame_equal(self.ev.load_predictions(species, 'val', 'species'), self.ev.load_predictions(self.p, 'val'))
        self.assertTrue(all(t == .15 for t in self.t['thresholds'].values()))

    def test_export_order_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.csv'
            export_predictions(path, self.p.clip_id.tolist(), self.p[LABEL_COLS[::-1]].to_numpy(), LABEL_COLS[::-1])
            loaded = self.ev.load_predictions(path, 'val')
            np.testing.assert_allclose(loaded[LABEL_COLS], self.p[LABEL_COLS])
            out = Path(tmp) / 'result'
            self.ev.evaluate_run(path, model='demo', seed=42, budget_percent=10, run_id='r', output_dir=out)
            with self.assertRaises(FileExistsError):
                self.ev.evaluate_run(path, model='demo', seed=42, budget_percent=10, run_id='r', output_dir=out)


if __name__ == '__main__':
    unittest.main()
