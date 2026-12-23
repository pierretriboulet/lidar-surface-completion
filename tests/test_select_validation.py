import copy
import unittest

from evaluation.select_validation import audit


def report(base, seed, error):
    tiles = ['a:0:0', 'b:0:0']
    rows = [dict(tile=t, pattern='holes', keep=.4, repeat=0, method=m,
                 n=n, mae_m=e) for t,n in zip(tiles,(10,100))
            for m,e in [('rbf',2.),('geounet',error if t.startswith('a') else error+1)]]
    return dict(evaluation_split='val', signature=f'{base}-{seed}',
                config=dict(architecture='hybrid', base_method=base, seed=seed,
                            patterns=['holes'], keeps=[.4], repeats=1, epochs=20),
                data_provenance=[{'site':'a'}, {'site':'b'}], data_kind='synthetic',
                split_tiles={'val':tiles}, site_regions={'a':'east','b':'west'}, results=rows)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.reports = [report(b,s,e) for b,e in [('idw',1.2),('rbf',.7)] for s in [17,31]]

    def run_audit(self):
        return audit(self.reports, ['hybrid'], ['idw','rbf'], [17,31])

    def test_equal_region_selection_is_deterministic(self):
        result = self.run_audit()
        self.assertEqual(result['selected']['base_method'], 'rbf')
        self.assertAlmostEqual(result['selected']['equal_region_config_mae_m'], 1.2)
        self.assertEqual(result['regions'], 2)
        self.reports.reverse()
        self.assertEqual(self.run_audit(), result)

    def test_reject_test_report(self):
        self.reports[0]['evaluation_split'] = 'test'
        with self.assertRaisesRegex(ValueError,'Only validation'):
            self.run_audit()

    def test_missing_run(self):
        self.reports.pop()
        with self.assertRaisesRegex(ValueError,'Missing campaign'):
            self.run_audit()

    def test_duplicate_run(self):
        self.reports.append(copy.deepcopy(self.reports[0]))
        with self.assertRaisesRegex(ValueError,'duplicate run'):
            self.run_audit()

    def test_missing_exposure(self):
        self.reports[0]['results'].pop()
        with self.assertRaisesRegex(ValueError,'validation exposures'):
            self.run_audit()

    def test_mismatch_control(self):
        self.reports[1]['results'][0]['mae_m'] = 999.
        with self.assertRaisesRegex(ValueError,'RBF controls differ'):
            self.run_audit()

    def test_mismatch_training(self):
        self.reports[1]['config']['epochs'] = 5
        with self.assertRaisesRegex(ValueError,'different fixed settings'):
            self.run_audit()

    def test_different_counts(self):
        self.reports[0]['results'][1]['n'] += 1
        with self.assertRaisesRegex(ValueError,'different cell counts'):
            self.run_audit()


if __name__ == '__main__':
    unittest.main()
