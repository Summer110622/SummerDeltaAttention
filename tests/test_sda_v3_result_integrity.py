"""Exercise precision evidence checks only on synthetic temporary files."""
import importlib.util
import itertools
from pathlib import Path
import tempfile
import unittest

from research.precision.integrity import policy_id, record_cohort, verified_raw

HAS_RESEARCH = all(importlib.util.find_spec(x) for x in ('pandas', 'scipy'))
if HAS_RESEARCH:
    import pandas as pd
    from research.precision import summarize as summary


class PrecisionManifest(unittest.TestCase):
    def test_policy_hash_binds_layout_and_all_settings(self):
        p = {'base': {'gate': [0., .75, 0.]}, 'tuned': {'beta': .03}}
        digest = policy_id('512/16384/4/16/K', p)
        self.assertEqual(digest, policy_id('512/16384/4/16/K', dict(reversed(list(p.items())))))
        self.assertNotEqual(digest, policy_id('512/16384/4/32/K', p))
        p['base']['gate'][1] = .74
        self.assertNotEqual(digest, policy_id('512/16384/4/16/K', p))
        with self.assertRaises(ValueError):
            policy_id('x', {'beta': float('nan')})

    def test_missing_swapped_or_stale_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            freeze = out/'freeze.json'
            freeze.write_bytes(b'{}')
            for cohort in ('A', 'B'):
                (out/f'test_{cohort}.csv.gz').write_bytes(b'same bytes')
                with self.assertRaises(FileNotFoundError):
                    verified_raw(out, cohort)
                record_cohort(out, cohort)
            (out/'test_B.manifest.json').write_bytes((out/'test_A.manifest.json').read_bytes())
            with self.assertRaisesRegex(ValueError, 'manifest'):
                verified_raw(out, 'B')
            freeze.write_bytes(b'{"different":true}')
            with self.assertRaisesRegex(ValueError, 'manifest'):
                verified_raw(out, 'A')


@unittest.skipUnless(HAS_RESEARCH, 'precision summaries require pandas and scipy')
class PrecisionCohort(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out/'freeze.json').write_bytes(b'{}')
        # This includes the audit's unselected 16D, sigma=1.5 stress cell.
        self.expected = {}
        for d, size in [(16, 12288), (32, 16384)]:
            digest = policy_id(f'512/16384/4/{d}/K', {'dev_mse': 1./d})
            self.expected[512, 16384, 4, d, 'K'] = (
                (512, size, 0, digest), [('tuned', 'soft32')])

    def frame(self, cohort):
        rows = []
        seeds = summary.TEST[cohort][:2]
        for seed, ident, alpha, sigma in itertools.product(
                seeds, self.expected, summary.ALPHA, summary.NOISE):
            n, cap, bits, d, method = ident
            rows.append([cohort, seed, n, alpha, cap, bits, method, d,
                         *self.expected[ident][0], sigma, 1.21, 1.19, 1.15125, 1.15125])
        return pd.DataFrame(rows, columns=summary.RAW_COLUMNS)

    def write(self, frame, cohort='A', record=True):
        frame.to_csv(self.out/f'test_{cohort}.csv.gz', index=False,
                     compression={'method': 'gzip', 'mtime': 0})
        if record:
            record_cohort(self.out, cohort)

    def read(self, cohort='A'):
        return summary.read_cohort(self.out, cohort, summary.TEST[cohort][:2], self.expected)

    def test_unselected_stress_tampering_in_either_cohort(self):
        for cohort in ('A', 'B'):
            with self.subTest(cohort=cohort):
                frame = self.frame(cohort)
                self.write(frame, cohort)
                pd.testing.assert_frame_equal(frame, self.read(cohort))
                idx = frame.index[(frame.d == 16) & (frame.sigma == 1.5)][0]
                frame.loc[idx, 'tuned'] = 123.456
                self.write(frame, cohort, record=False)
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    self.read(cohort)
                # The unselected policy uses softmax, so its tuned and soft32
                # columns must agree even if this erroneous file is rehashed.
                record_cohort(self.out, cohort)
                with self.assertRaisesRegex(ValueError, 'identical settings'):
                    self.read(cohort)

    def test_same_wrong_settings_in_both_cohorts_even_with_new_manifest(self):
        for cohort in ('A', 'B'):
            with self.subTest(cohort=cohort):
                frame = self.frame(cohort)
                idx = frame.index[(frame.d == 16) & (frame.sigma == 1.5)][0]
                frame.loc[idx, 'policy_id'] = frame.loc[frame.d == 32, 'policy_id'].iloc[0]
                self.write(frame, cohort)
                with self.assertRaisesRegex(ValueError, 'policy ID'):
                    self.read(cohort)

    def test_invalid_grid_or_payload_even_with_new_manifest(self):
        original = self.frame('A')
        for column, value in [('d', 17), ('bytes', 12000), ('state_bytes', 1),
                              ('b', 511), ('alpha', .1), ('sigma', .3), ('cohort', 'B'),
                              ('seed', 2300000), ('base', -1.), ('soft32', float('inf'))]:
            with self.subTest(column=column):
                frame = original.copy()
                frame.loc[0, column] = value
                self.write(frame)
                with self.assertRaises(ValueError):
                    self.read()
        for frame in [original.iloc[1:], original.drop(columns=['policy_id']),
                      pd.concat([original.iloc[1:], original.iloc[1:2]])]:
            with self.subTest(shape=frame.shape):
                self.write(frame)
                with self.assertRaises(ValueError):
                    self.read()
