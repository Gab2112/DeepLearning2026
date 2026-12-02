import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.data.spatiotemporal_split import (
    ALL_SPLITS, build_spatiotemporal_split, classify_window, window_bounds,
)


def days(start, length):
    return np.datetime64(start, 'D') + np.arange(length).astype('timedelta64[D]')


def make_tile(root, name, starts):
    histories = np.empty(len(starts), dtype=object)
    futures = np.empty(len(starts), dtype=object)
    targets = np.empty((len(starts), 3), dtype=object)
    for i, start in enumerate(starts):
        d = days(start, 8).astype(str)
        histories[i] = d[:3].tolist()
        futures[i] = d[3:].tolist()
        targets[i] = d[[3, 5, 7]]
    path = root / (name + '.npz')
    np.savez(path, history_timestamps=histories, future_timestamps=futures,
             target_timestamps=targets)
    path.with_suffix('.json').write_text(json.dumps({'metadata_records': [{'climate': 'Cfb'} for _ in starts]}))
    return path


class SpatiotemporalSplitTests(unittest.TestCase):
    def test_calendar_boundaries(self):
        kwargs = dict(fitting_tile=True, fit_start=np.datetime64('2017-01-01'),
                      cutoff=np.datetime64('2019-01-01'), validation_start=np.datetime64('2019-01-31'),
                      validation_end=np.datetime64('2020-01-01'))
        for start, end, expected in [
            ('2018-12-01', '2018-12-31', 'fitting'),
            ('2018-12-01', '2019-01-01', 'excluded'),
            ('2019-01-30', '2019-02-05', 'excluded'),
            ('2019-01-31', '2019-02-05', 'val_temporal'),
            ('2019-12-25', '2020-01-01', 'excluded'),
            ('2020-01-01', '2020-01-08', 'reserve'),
            ('2016-12-31', '2017-01-10', 'excluded'),
        ]:
            with self.subTest(start=start, end=end):
                self.assertEqual(classify_window(np.datetime64(start), np.datetime64(end), **kwargs)[0], expected)
        kwargs['fitting_tile'] = False
        self.assertEqual(classify_window(np.datetime64('2018-01-01'), np.datetime64('2018-01-08'), **kwargs)[0], 'val_spatial')
        self.assertEqual(classify_window(np.datetime64('2019-02-01'), np.datetime64('2019-02-08'), **kwargs)[0], 'val_combined')

    def test_full_window_support(self):
        h = days('2018-12-25', 3)
        f = days('2018-12-28', 10)
        t = f[[0, 3, 6]]
        start, end = window_bounds(h, f, t)
        self.assertEqual(start, h[0]); self.assertEqual(end, f[-1])

    def test_malformed_timestamps(self):
        h = days('2018-01-01', 3); f = days('2018-01-04', 5); t = f[[0, 2, 4]]
        for bad in [([], f, t), (h[::-1], f, t), (['NaT'], f, t), (h, h, t), (h, f, t[:2]), (h, f, days('2019-01-01', 3))]:
            with self.subTest(bad=str(bad)):
                with self.assertRaises(ValueError):
                    window_bounds(*bad)

    def test_manifest_partition_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'train_multi_output_clear_sky'; root.mkdir()
            starts = ['2018-06-01', '2018-12-29', '2019-01-10', '2019-03-01', '2019-12-29', '2020-02-01']
            for name in ['A', 'B', 'C', 'D']:
                make_tile(root, name, starts)
            m = build_spatiotemporal_split(root, num_val_tiles=2)
            self.assertEqual(m, build_spatiotemporal_split(root, num_val_tiles=2))
            self.assertEqual(m['total_windows'], 24)
            self.assertEqual(m['excluded_reasons'], {'cutoff_or_embargo': 8, 'crosses_validation_end': 4})
            self.assertEqual(set(m['fitting_tiles']) & set(m['held_out_tiles']), set())
            ids = [(tile, i) for name in ALL_SPLITS for tile, indices in m['splits'][name].items() for i in indices]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {(tile, i) for tile in ['A', 'B', 'C', 'D'] for i in range(6)})
            for name in ['fitting', 'val_spatial', 'val_temporal', 'val_combined']:
                self.assertEqual(m['counts'][name]['windows'], 2)

    def test_unseen_fitting_tile_is_not_pure_temporal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'train_multi_output_clear_sky'; root.mkdir()
            a = make_tile(root, 'A', ['2018-06-01', '2019-03-01'])
            b = make_tile(root, 'B', ['2019-03-01'])
            c = make_tile(root, 'C', ['2018-06-01', '2019-03-01'])
            with patch('src.data.spatiotemporal_split.get_train_val_tile_split', return_value=([a,b],[c],{})):
                m = build_spatiotemporal_split(root, num_val_tiles=1)
            self.assertEqual(m['fitting_tiles_without_eligible_windows'], ['B'])
            self.assertNotIn('B', m['splits']['val_temporal'])
            self.assertEqual(m['splits']['excluded']['B'], [0])
            self.assertEqual(m['excluded_reasons']['no_eligible_fitting_history'], 1)

    def test_reject_non_train_and_invalid_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                build_spatiotemporal_split(Path(tmp) / 'ood-s_chopped_multi_output_clear_sky')
            root = Path(tmp) / 'train_multi_output_clear_sky'; root.mkdir()
            for kwargs in [{'embargo_days': -1}, {'cutoff': '2019'}, {'embargo_days': 365}]:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    build_spatiotemporal_split(root, **kwargs)


if __name__ == '__main__':
    unittest.main()
