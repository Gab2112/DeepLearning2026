import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data.audit_spatiotemporal_split import audit, canonical_hash, overlap_example


class SpatiotemporalAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'train_multi_output_clear_sky'
        self.root.mkdir()
        self.manifest = {
            'schema_version': 1, 'protocol': 'spatiotemporal',
            'source_directory': self.root.name,
            'fit_start': '2017-01-01', 'cutoff': '2019-01-01',
            'validation_start': '2019-01-31', 'validation_end': '2020-01-01',
            'embargo_days': 30, 'fitting_tiles': ['A'], 'held_out_tiles': ['B'],
            'fitting_tiles_without_eligible_windows': [], 'tile_window_counts': {},
            'tile_timestamp_sha256': {}, 'excluded_reasons': {}, 'total_windows': 4,
            'splits': {'fitting': {'A': [0]}, 'val_spatial': {'B': [0]},
                       'val_temporal': {'A': [1]}, 'val_combined': {'B': [1]},
                       'reserve': {}, 'excluded': {}},
        }
        for tile in ('A','B'):
            h = np.array([['2018-12-27','2018-12-28'], ['2019-01-31','2019-02-01']])
            f = np.array([['2018-12-29','2018-12-30','2018-12-31'], ['2019-02-02','2019-02-03','2019-02-04']])
            t = f.copy()
            np.savez(self.root / f'{tile}.npz', history_timestamps=h, future_timestamps=f,
                     target_timestamps=t, future_target_positions=np.array([[0,1,2],[0,1,2]]))
            records = [{'area':tile, 'csv':f'{tile}_source.csv', 'history_start':hr[0],
                        'history_end':hr[-1], 'future_start':tr[0], 'future_end':tr[-1]}
                       for hr,tr in zip(h,t)]
            (self.root / f'{tile}.json').write_text(json.dumps({'metadata_records':records}), encoding='utf-8')
            digest = hashlib.sha256()
            for rows in zip(h,f,t):
                for row in rows:
                    ts = row.astype('datetime64[ns]').astype('<i8')
                    digest.update(len(ts).to_bytes(8,'little'))
                    digest.update(ts.tobytes())
            self.manifest['tile_timestamp_sha256'][tile] = digest.hexdigest()
            self.manifest['tile_window_counts'][tile] = 2
        self.manifest['counts'] = {s:{'windows':sum(map(len, tiles.values())), 'tiles':len(tiles)} for s,tiles in self.manifest['splits'].items()}
        self.rehash(self.manifest)

    def rehash(self, manifest):
        manifest['manifest_sha256'] = canonical_hash(manifest)

    def test_valid_and_shared_source_without_overlap(self):
        report = audit(self.root,self.manifest)
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['full_empty_calendar_days_between_periods'],30)
        self.assertEqual(report['pairwise_active_splits']['fitting__val_temporal']['shared_source_csv_ids'],1)

    def test_manifest_tamper(self):
        m = copy.deepcopy(self.manifest); m['total_windows'] = 5
        with self.assertRaisesRegex(ValueError,'Manifest SHA-256 mismatch'):
            audit(self.root,m)

    def test_duplicate_window_even_with_valid_hash(self):
        m = copy.deepcopy(self.manifest); m['splits']['reserve']['A'] = [0]; self.rehash(m)
        with self.assertRaisesRegex(ValueError,'multiple split memberships'):
            audit(self.root,m)

    def test_missing_window_even_with_valid_hash(self):
        m = copy.deepcopy(self.manifest); m['splits']['val_temporal'] = {}; self.rehash(m)
        with self.assertRaisesRegex(ValueError,'missing window membership'):
            audit(self.root,m)

    def test_wrong_temporal_assignment(self):
        m = copy.deepcopy(self.manifest); m['splits']['fitting']['A'] = [1]; m['splits']['val_temporal']['A'] = [0]; self.rehash(m)
        with self.assertRaisesRegex(ValueError,'assigned val_temporal, expected fitting'):
            audit(self.root,m)

    def test_metadata_mismatch(self):
        p = self.root/'A.json'; obj=json.loads(p.read_text()); obj['metadata_records'][0]['history_start']='2018-12-26'; p.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,'metadata history_start mismatch'):
            audit(self.root,self.manifest)

    def test_shared_source_across_tiles(self):
        p = self.root/'B.json'; obj=json.loads(p.read_text()); obj['metadata_records'][0]['csv']='A_source.csv'; p.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,'Source CSV identity shared across distinct tiles'):
            audit(self.root,self.manifest)

    def test_timestamp_digest_mismatch(self):
        m = copy.deepcopy(self.manifest); m['tile_timestamp_sha256']['A']='0'*64; self.rehash(m)
        with self.assertRaisesRegex(ValueError,'timestamp SHA-256 mismatch'):
            audit(self.root,m)

    def test_target_position_mismatch(self):
        p=self.root/'A.npz'
        with np.load(p) as a: payload={k:a[k] for k in a.files}
        payload['future_target_positions'][0]=[0,0,2]; np.savez(p,**payload)
        with self.assertRaisesRegex(ValueError,'target positions mismatch'):
            audit(self.root,self.manifest)

    def test_closed_interval_overlap_and_nonoverlap(self):
        self.assertEqual(overlap_example([(3,8,'a')],[(8,10,'b')]),['a','b'])
        self.assertIsNone(overlap_example([(3,8,'a')],[(9,10,'b')]))
        self.assertEqual(overlap_example([(20,25,'c'),(1,10,'a')],[(5,6,'b')]),['a','b'])
        self.assertIsNone(overlap_example([],[(1,2,'a')]))

    def test_refuse_external_directory(self):
        with self.assertRaisesRegex(ValueError,'Only the official training directory'):
            audit(self.root.parent/'ood-s_chopped_multi_output_clear_sky',self.manifest)


if __name__ == '__main__':
    unittest.main()
