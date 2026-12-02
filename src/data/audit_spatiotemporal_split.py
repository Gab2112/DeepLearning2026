"""Read-only audit of a window-level spatiotemporal manifest (schema v1).

Only trusted local training NPZ files are opened. No fitting or external split
access. Raises on any failed invariant; source reuse across time is permitted
only when the corresponding full window intervals do not intersect.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

TRAIN_DIR = 'train_multi_output_clear_sky'
ACTIVE = ('fitting', 'val_spatial', 'val_temporal', 'val_combined')
ALL = (*ACTIVE, 'reserve', 'excluded')
KEYS = ('history_timestamps', 'future_timestamps', 'target_timestamps')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_hash(manifest):
    payload = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def timestamps(row, label):
    x = np.asarray(row).astype('datetime64[ns]')
    require(x.ndim == 1 and x.size > 0 and not np.isnat(x).any(), f'{label}: malformed timestamps')
    require(np.all(x[1:] > x[:-1]), f'{label}: non-increasing timestamps')
    return x


def overlap_example(left, right):
    """Return first cross-set closed interval intersection, or None.

    Entries are (start_ns, end_ns, stable_window_id). Inputs may be unsorted.
    O(n log n + m log m) time, no quadratic pair enumeration.
    """
    a, b = sorted(left), sorted(right)
    i = j = 0
    while i < len(a) and j < len(b):
        x, y = a[i], b[j]
        if max(x[0], y[0]) <= min(x[1], y[1]):
            return [x[2], y[2]]
        if x[1] < y[0]:
            i += 1
        else:
            j += 1
    return None


def audit(data_dir, manifest):
    root = Path(data_dir).resolve()
    require(root.name == TRAIN_DIR, 'Only the official training directory is accepted')
    require(manifest.get('schema_version') == 1 and manifest.get('protocol') == 'spatiotemporal' and manifest.get('source_directory') == TRAIN_DIR, 'Unexpected manifest format')
    require(canonical_hash(manifest) == manifest.get('manifest_sha256'), 'Manifest SHA-256 mismatch')
    require(set(manifest['splits']) == set(ALL), 'Unexpected split names')
    files = {p.stem: p for p in root.glob('*.npz')}
    require(all(p.resolve().parent == root for p in files.values()), 'Tile outside training directory')
    fit, held = set(manifest['fitting_tiles']), set(manifest['held_out_tiles'])
    require(not fit & held and fit | held == set(files), 'Invalid geographic partition')
    require(len(fit) == len(manifest['fitting_tiles']) and len(held) == len(manifest['held_out_tiles']), 'Duplicate nominal tile')
    for key in ('tile_window_counts', 'tile_timestamp_sha256'):
        require(set(manifest[key]) == set(files), f'{key}: tile set mismatch')
    for name in ALL:
        require(set(manifest['splits'][name]) <= set(files), f'{name}: unknown tile')
    actual_fit = set(manifest['splits']['fitting'])
    require(actual_fit <= fit, 'Fitting contains held-out tile')
    require(set(manifest['splits']['val_temporal']) <= actual_fit, 'Temporal validation contains unseen fitting tile')
    require(set(manifest['splits']['val_spatial']) <= held and set(manifest['splits']['val_combined']) <= held, 'Spatial validation contains fitting tile')
    require(set(manifest['fitting_tiles_without_eligible_windows']) == fit - actual_fit, 'Empty fitting tile list mismatch')
    dates = [np.datetime64(manifest[k], 'D') for k in ('fit_start','cutoff','validation_start','validation_end')]
    first, cutoff, val_start, end = dates
    require(not any(np.isnat(d) for d in dates) and first < cutoff <= val_start < end, 'Invalid dates')
    require(int((val_start-cutoff)/np.timedelta64(1,'D')) == manifest['embargo_days'], 'Embargo mismatch')
    stats = {s: {'windows': 0, 'tiles': set(), 'min': None, 'max': None, 'sources': set()} for s in ALL}
    by_source = {s: defaultdict(list) for s in ACTIVE}
    source_tiles = defaultdict(set)
    reasons = Counter()
    total = 0
    max_span = 0
    for tile, path in sorted(files.items()):
        metadata_path = path.with_suffix('.json')
        require(metadata_path.resolve().parent == root, f'{tile}: metadata outside training directory')
        records = json.loads(metadata_path.read_text(encoding='utf-8'))['metadata_records']
        with np.load(path, allow_pickle=True) as a:
            arrays = [a[k] for k in KEYS]
            positions = a['future_target_positions']
            n = len(arrays[0])
            require(all(len(x) == n for x in (*arrays, positions, records)), f'{tile}: row counts mismatch')
            require(n == manifest['tile_window_counts'][tile], f'{tile}: manifest row count mismatch')
            membership = [None] * n
            for s in ALL:
                indices = manifest['splits'][s].get(tile, [])
                require(isinstance(indices, list) and all(type(i) is int and 0 <= i < n for i in indices), f'{tile}/{s}: invalid index')
                require(indices == sorted(set(indices)), f'{tile}/{s}: duplicate or unsorted index')
                for i in indices:
                    require(membership[i] is None, f'{tile}:{i}: multiple split memberships')
                    membership[i] = s
            require(all(s is not None for s in membership), f'{tile}: missing window membership')
            digest = hashlib.sha256()
            for i, rows in enumerate(zip(*arrays)):
                label = f'{tile}:{i}'
                h, f, t = [timestamps(r, label+'/'+k) for r,k in zip(rows, KEYS)]
                require(h[-1] < f[0] and len(t) == 3 and np.isin(t,f).all(), f'{label}: chronology/target alignment')
                pos = np.asarray(positions[i])
                require(pos.shape == (3,) and np.issubdtype(pos.dtype, np.integer) and np.all((pos >= 0) & (pos < len(f))) and np.array_equal(f[pos],t), f'{label}: target positions mismatch')
                for row in (h,f,t):
                    digest.update(len(row).to_bytes(8,'little'))
                    digest.update(row.astype('<i8').tobytes())
                lo, hi = h[0], f[-1]
                max_span = max(max_span, int((hi.astype('datetime64[D]')-lo.astype('datetime64[D]'))/np.timedelta64(1,'D'))+1)
                r = records[i]
                require(r.get('area') == tile and isinstance(r.get('csv'),str) and bool(r['csv'].strip()), f'{label}: missing source identity')
                # Metadata future_start is the first clear-sky target, not the first daily covariate.
                for key, expected in [('history_start',h[0]),('history_end',h[-1]),('future_start',t[0]),('future_end',t[-1])]:
                    require(np.datetime64(r[key],'ns') == expected, f'{label}: metadata {key} mismatch')
                source = r['csv'].replace('\\','/').rsplit('/',1)[-1]
                source_tiles[source].add(tile)
                s = membership[i]
                if lo >= first and hi < cutoff:
                    expected = 'fitting' if tile in fit else 'val_spatial'
                elif lo >= val_start and hi < end:
                    if tile in held:
                        expected = 'val_combined'
                    elif tile in actual_fit:
                        expected = 'val_temporal'
                    else:
                        expected = 'excluded'; reasons['no_eligible_fitting_history'] += 1
                elif lo >= end:
                    expected = 'reserve'
                else:
                    expected = 'excluded'
                    reasons['before_fit_start' if lo < first else 'crosses_validation_end' if hi >= end else 'cutoff_or_embargo'] += 1
                require(s == expected, f'{label}: assigned {s}, expected {expected}')
                st = stats[s]; st['windows'] += 1; st['tiles'].add(tile); st['sources'].add(source)
                st['min'] = lo if st['min'] is None else min(st['min'],lo)
                st['max'] = hi if st['max'] is None else max(st['max'],hi)
                if s in ACTIVE:
                    by_source[s][source].append((int(lo.astype('int64')),int(hi.astype('int64')),label))
            require(digest.hexdigest() == manifest['tile_timestamp_sha256'][tile], f'{tile}: timestamp SHA-256 mismatch')
            total += n
    require(total == manifest['total_windows'], 'Total count mismatch')
    require(dict(reasons) == manifest['excluded_reasons'], 'Exclusion reason counts mismatch')
    for s, st in stats.items():
        require({'windows':st['windows'],'tiles':len(st['tiles'])} == manifest['counts'][s], f'{s}: count mismatch')
        require(s not in ACTIVE or st['windows'] > 0, f'{s}: empty active split')
    # Full global support must be separated across early/late cohorts, even for different source files.
    early_max = max(stats[s]['max'] for s in ('fitting','val_spatial'))
    late_min = min(stats[s]['min'] for s in ('val_temporal','val_combined'))
    gap = int((late_min.astype('datetime64[D]') - early_max.astype('datetime64[D]')) / np.timedelta64(1,'D')) - 1
    require(gap >= manifest['embargo_days'], 'Full-interval embargo violated')
    cross_tile_sources = {k: sorted(v) for k,v in source_tiles.items() if len(v)>1}
    require(not cross_tile_sources, 'Source CSV identity shared across distinct tiles')
    pairs = {}
    for left,right in combinations(ACTIVE,2):
        shared = set(by_source[left]) & set(by_source[right])
        conflicts = [(s,overlap_example(by_source[left][s],by_source[right][s])) for s in sorted(shared)]
        conflicts = [(s,p) for s,p in conflicts if p is not None]
        require(not conflicts, f'{left}/{right}: overlapping source intervals: {conflicts[:3]}')
        pairs[f'{left}__{right}'] = {'shared_source_csv_ids':len(shared),'source_ids_with_overlapping_intervals':0,'shared_tiles':len(stats[left]['tiles'] & stats[right]['tiles'])}
    return {'status':'PASS','manifest_sha256':manifest['manifest_sha256'],'total_windows':total,'tile_timestamp_hashes_verified':len(files),'metadata_rows_verified':total,'target_positions_verified':total,'unique_source_csv_ids':len(source_tiles),'source_ids_shared_across_tiles':0,'max_window_calendar_span_days':max_span,'early_latest_timestamp':str(early_max),'late_earliest_timestamp':str(late_min),'full_empty_calendar_days_between_periods':gap,'pairwise_active_splits':pairs,'splits':{s:{'windows':st['windows'],'tiles':len(st['tiles']),'source_csv_ids':len(st['sources']),'min_timestamp':str(st['min']),'max_timestamp':str(st['max'])} for s,st in stats.items()},'excluded_reasons':dict(reasons),'scope':'official train timestamps, manifest membership and sibling JSON source identifiers only; physical footprint identity and model/scaler fitting not certified'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('DATA')/TRAIN_DIR)
    p.add_argument('--manifest',type=Path,default=Path('runs/spatiotemporal/split.json'))
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    require(not args.output.resolve().is_relative_to(args.data_dir.resolve()),'Audit output must be outside training data')
    require(args.output.resolve()!=args.manifest.resolve(),'Audit output must not overwrite manifest')
    report = audit(args.data_dir,json.loads(args.manifest.read_text(encoding='utf-8')))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
