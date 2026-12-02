"""Window-level internal splits; no dataset mutation or model fitting.

Use trusted, local NPZ files (the official format contains object arrays).
Keep the existing geographic splitter unchanged. The manifest is the contract
for subsequent scaler, imputer and forecaster integrations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data.splits import get_train_val_tile_split

TRAIN_DIR_NAME = 'train_multi_output_clear_sky'
ACTIVE_SPLITS = ('fitting', 'val_spatial', 'val_temporal', 'val_combined')
ALL_SPLITS = (*ACTIVE_SPLITS, 'reserve', 'excluded')
TIMESTAMP_KEYS = ('history_timestamps', 'future_timestamps', 'target_timestamps')


def _date(value: str) -> np.datetime64:
    """Require a calendar date, not an ambiguous timestamp or year alone."""
    try:
        date = np.datetime64(value, 'D')
        if np.isnat(date) or str(date) != value:
            raise ValueError
        return date
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Expected ISO calendar date YYYY-MM-DD, got {value!r}') from exc


def _timestamps(row: Any, label: str) -> np.ndarray:
    raw = np.asarray(row)
    if raw.ndim != 1 or not raw.size:
        raise ValueError(f'{label}: expected nonempty one-dimensional timestamps')
    try:
        values = raw.astype('datetime64[ns]')
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label}: invalid timestamps') from exc
    if np.isnat(values).any() or np.any(values[1:] <= values[:-1]):
        raise ValueError(f'{label}: timestamps must be valid and strictly increasing')
    return values


def window_bounds(history: Any, future: Any, target: Any, *, label: str = 'window') -> tuple[np.datetime64, np.datetime64]:
    """Use full history + future + target support, not target year alone."""
    h, f, t = (_timestamps(row, f'{label}/{key}') for row, key in zip((history, future, target), TIMESTAMP_KEYS))
    if h[-1] >= f[0]:
        raise ValueError(f'{label}: history must end before future begins')
    if len(t) != 3 or not np.isin(t, f).all():
        raise ValueError(f'{label}: expected three target dates contained in future')
    return h[0], max(f[-1], t[-1])


def classify_window(start: np.datetime64, end: np.datetime64, *, fitting_tile: bool,
                    fit_start: np.datetime64, cutoff: np.datetime64,
                    validation_start: np.datetime64, validation_end: np.datetime64) -> tuple[str, str | None]:
    if start >= fit_start and end < cutoff:
        return ('fitting' if fitting_tile else 'val_spatial'), None
    if start >= validation_start and end < validation_end:
        return ('val_temporal' if fitting_tile else 'val_combined'), None
    if start >= validation_end:
        return 'reserve', None
    if start < fit_start:
        return 'excluded', 'before_fit_start'
    if end >= validation_end:
        return 'excluded', 'crosses_validation_end'
    return 'excluded', 'cutoff_or_embargo'


def build_spatiotemporal_split(data_dir: str | Path, *, num_val_tiles: int = 14,
                              split_seed: int = 42, fit_start: str = '2017-01-01',
                              cutoff: str = '2019-01-01', validation_end: str = '2020-01-01',
                              embargo_days: int = 30) -> dict:
    """Partition every train window exactly once using stable tile + row IDs.

    Cutoff and validation_end are exclusive upper bounds for the preceding
    periods. The embargo starts at cutoff (inclusive); validation starts at
    cutoff + embargo_days (inclusive). Windows crossing a boundary are excluded.
    No official evaluation directory is opened.
    """
    root = Path(data_dir).resolve()
    if root.name != TRAIN_DIR_NAME:
        raise ValueError(f'Only the official training directory ({TRAIN_DIR_NAME}) is accepted: {root}')
    if isinstance(embargo_days, bool) or not isinstance(embargo_days, int) or embargo_days < 0:
        raise ValueError('embargo_days must be a nonnegative integer')
    first, boundary, last = map(_date, (fit_start, cutoff, validation_end))
    val_start = boundary + np.timedelta64(embargo_days, 'D')
    if not first < boundary <= val_start < last:
        raise ValueError('Expected fit_start < cutoff <= validation_start < validation_end')
    fit_tiles, held_tiles, climate_summary = get_train_val_tile_split(root, num_val_tiles=num_val_tiles, seed=split_seed)
    fit_names = {p.stem for p in fit_tiles}
    held_names = {p.stem for p in held_tiles}
    if fit_names & held_names:
        raise ValueError('Geographic split is not disjoint')
    manifest = {
        'schema_version': 1,
        'protocol': 'spatiotemporal',
        'source_directory': TRAIN_DIR_NAME,
        'split_seed': split_seed,
        'fit_start': fit_start,
        'cutoff': cutoff,
        'embargo_days': embargo_days,
        'validation_start': str(val_start),
        'validation_end': validation_end,
        'fitting_tiles': sorted(fit_names),
        'held_out_tiles': sorted(held_names),
        'climate_summary': climate_summary,
        'splits': {name: {} for name in ALL_SPLITS},
        'tile_window_counts': {},
        'tile_timestamp_sha256': {},
        'excluded_reasons': {},
    }
    for path in sorted((*fit_tiles, *held_tiles), key=lambda p: p.name):
        if path.resolve().parent != root:
            raise ValueError(f'Tile points outside official train: {path}')
        tile = path.stem
        digest = hashlib.sha256()
        with np.load(path, allow_pickle=True) as archive:
            arrays = [archive[key] for key in TIMESTAMP_KEYS]
            n = len(arrays[0])
            if any(len(arr) != n for arr in arrays):
                raise ValueError(f'{tile}: inconsistent timestamp window counts')
            manifest['tile_window_counts'][tile] = n
            for i, rows in enumerate(zip(*arrays)):
                start, end = window_bounds(*rows, label=f'{tile}:{i}')
                # Bind the manifest to row order and actual timestamp sequences.
                for row in rows:
                    ts = np.asarray(row).astype('datetime64[ns]').astype('<i8')
                    digest.update(len(ts).to_bytes(8, 'little'))
                    digest.update(ts.tobytes())
                name, reason = classify_window(start, end, fitting_tile=tile in fit_names,
                                              fit_start=first, cutoff=boundary,
                                              validation_start=val_start, validation_end=last)
                manifest['splits'][name].setdefault(tile, []).append(i)
                if reason:
                    manifest['excluded_reasons'][reason] = manifest['excluded_reasons'].get(reason, 0) + 1
        manifest['tile_timestamp_sha256'][tile] = digest.hexdigest()
    # A geographically assigned fitting tile can lack eligible early windows.
    # Its late windows cannot measure a purely temporal shift: retain them in
    # the excluded partition rather than silently mixing spatial novelty in.
    no_history_tiles = sorted(fit_names - manifest['splits']['fitting'].keys())
    manifest['fitting_tiles_without_eligible_windows'] = no_history_tiles
    for tile in no_history_tiles:
        indices = manifest['splits']['val_temporal'].pop(tile, [])
        if indices:
            excluded = manifest['splits']['excluded'].setdefault(tile, [])
            excluded.extend(indices)
            excluded.sort()
            reason = 'no_eligible_fitting_history'
            manifest['excluded_reasons'][reason] = manifest['excluded_reasons'].get(reason, 0) + len(indices)
    manifest['counts'] = {name: {'windows': sum(map(len, tiles.values())), 'tiles': len(tiles)}
                          for name, tiles in manifest['splits'].items()}
    if any(not manifest['counts'][name]['windows'] for name in ACTIVE_SPLITS):
        raise ValueError('At least one active split is empty; check periods and geographic allocation')
    total = sum(manifest['tile_window_counts'].values())
    if sum(info['windows'] for info in manifest['counts'].values()) != total:
        raise RuntimeError('Window accounting failed')
    manifest['total_windows'] = total
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    manifest['manifest_sha256'] = hashlib.sha256(canonical).hexdigest()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('DATA') / TRAIN_DIR_NAME)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-val-tiles', type=int, default=14)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--fit-start', default='2017-01-01')
    parser.add_argument('--cutoff', default='2019-01-01')
    parser.add_argument('--validation-end', default='2020-01-01')
    parser.add_argument('--embargo-days', type=int, default=30)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error('Write the manifest outside the original training directory')
    manifest = build_spatiotemporal_split(args.data_dir, num_val_tiles=args.num_val_tiles,
                                        split_seed=args.split_seed, fit_start=args.fit_start,
                                        cutoff=args.cutoff, validation_end=args.validation_end,
                                        embargo_days=args.embargo_days)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({key: manifest[key] for key in ('counts', 'excluded_reasons', 'total_windows', 'manifest_sha256')}, indent=2))


if __name__ == '__main__':
    main()
