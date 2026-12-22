from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extract_landmarks import extract_dataset_landmarks


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not-installed'


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def _write_env_snapshot(path: Path, args: argparse.Namespace) -> dict:
    info = {
        'python': sys.version.split()[0],
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'packages': {name: _pkg_version(name) for name in [
            'mediapipe', 'numpy', 'opencv-python', 'opencv-contrib-python',
            'pandas', 'tqdm']},
        'config': {k: str(v) if isinstance(v, Path) else v
                   for k, v in vars(args).items()},
    }
    _write_json(path, info)
    return info


def _validate_audit(args: argparse.Namespace) -> pd.DataFrame:
    if not args.audit_csv.is_file():
        raise FileNotFoundError(f'Audit CSV not found: {args.audit_csv}')
    if not args.raw_root.is_dir():
        raise FileNotFoundError(f'Raw dataset not found: {args.raw_root}')
    df = pd.read_csv(args.audit_csv)
    required = {'rel_path', 'class_name'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing CSV columns: {required - set(df.columns)}')
    if df.empty or df[list(required)].isna().any().any():
        raise ValueError('Audit is empty or contains missing paths/labels.')
    if df['rel_path'].duplicated().any():
        raise ValueError('Duplicate video paths in audit CSV.')
    paths = [Path(str(p)) for p in df['rel_path']]
    if any(p.is_absolute() or '..' in p.parts for p in paths):
        raise ValueError('Audit must contain safe relative video paths.')
    if len({p.with_suffix('.npy') for p in paths}) != len(paths):
        raise ValueError('Multiple videos map to the same feature filename.')
    return df


def _audit_saved_arrays(manifest: pd.DataFrame, target_frames: int,
                        expected_features: int) -> pd.DataFrame:
    records = []
    for row in manifest.itertuples(index=False):
        path = Path(row.output_path)
        status = 'extraction_error'
        ratio = None
        error = str(row.error) if pd.notna(row.error) else ''
        shape = ''
        if row.status in {'ok', 'skipped_existing'}:
            if not path.is_file():
                status = 'missing_npy'
            else:
                try:
                    arr = np.load(path, allow_pickle=False)
                    shape = str(arr.shape)
                    if arr.shape != (target_frames, expected_features):
                        status = 'bad_shape'
                    elif not np.isfinite(arr).all():
                        status = 'non_finite'
                    else:
                        ratio = float(np.any(arr[:, -126:] != 0, axis=1).mean())
                        status = 'valid' if ratio > 0 else 'no_hands'
                except Exception as exc:
                    status = 'unreadable_npy'
                    error = str(exc)
        records.append({'rel_path': row.rel_path, 'class_name': row.class_name,
                        'output_path': str(path), 'extraction_status': row.status,
                        'status': status, 'shape': shape,
                        'saved_hand_ratio': ratio, 'error': error})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description='Bulk landmark extraction and quality checks.')
    parser.add_argument('--audit-csv', type=Path, default=PROJECT_ROOT / 'results/ssl400_audit_clean.csv')
    parser.add_argument('--raw-root', type=Path, default=PROJECT_ROOT / 'data/raw/ssl400')
    parser.add_argument('--out-dir', type=Path, default=PROJECT_ROOT / 'data/landmarks/ssl400')
    parser.add_argument('--report-dir', type=Path, default=PROJECT_ROOT / 'results/extraction_runs')
    parser.add_argument('--target-frames', type=int, default=32)
    parser.add_argument('--max-videos', type=int, default=None)
    parser.add_argument('--include-iris', action='store_true')
    parser.add_argument('--running-mode', choices=['video', 'image'], default='video')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.target_frames < 1 or (args.max_videos is not None and args.max_videos < 1):
        parser.error('Frame and video limits must be positive.')
    inventory = _validate_audit(args)
    selected = inventory.iloc[:args.max_videos] if args.max_videos is not None else inventory
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report_dir = args.report_dir / f'{args.out_dir.name}_{run_id}'
    report_dir.mkdir(parents=True, exist_ok=False)
    env = _write_env_snapshot(report_dir / 'extraction_env.json', args)
    print('Environment:', json.dumps(env['packages']))
    print(f'Selected videos: {len(selected)} / {len(inventory)}')
    print(f'Mode: {args.running_mode} | Frames: {args.target_frames}')
    # The existing extractor overwrites its output manifest; preserve it first.
    old_manifest = args.out_dir / 'manifest.csv'
    if old_manifest.is_file():
        (report_dir / 'previous_manifest.csv').write_bytes(old_manifest.read_bytes())
    start = time.perf_counter()
    try:
        manifest = extract_dataset_landmarks(
            audit_csv=args.audit_csv, raw_root=args.raw_root, out_dir=args.out_dir,
            target_frames=args.target_frames, max_videos=args.max_videos,
            include_iris=args.include_iris, overwrite=args.overwrite,
            running_mode=args.running_mode)
    except Exception as exc:
        _write_json(report_dir / 'run_error.json', {'error': str(exc)})
        raise
    manifest.to_csv(report_dir / 'manifest.csv', index=False)
    if manifest.empty or manifest['rel_path'].tolist() != selected['rel_path'].tolist():
        raise RuntimeError('Extraction manifest does not match selected audit rows.')
    expected_features = 1692 if args.include_iris else 1662
    quality = _audit_saved_arrays(manifest, args.target_frames, expected_features)
    quality.to_csv(report_dir / 'extraction_coverage.csv', index=False)
    failed = quality[quality['status'] != 'valid']
    failed.to_csv(report_dir / 'failed_videos.csv', index=False)
    selected[selected['rel_path'].isin(failed['rel_path'])].to_csv(
        report_dir / 'retry_audit.csv', index=False)
    classes = quality.assign(valid=quality['status'].eq('valid').astype(int)).groupby('class_name').agg(
        total_videos=('status', 'size'), valid_videos=('valid', 'sum'))
    classes['failed_videos'] = classes['total_videos'] - classes['valid_videos']
    classes['failure_percent'] = (100 * classes['failed_videos'] / classes['total_videos']).round(2)
    classes.to_csv(report_dir / 'class_summary.csv')
    counts = {str(k): int(v) for k, v in quality['status'].value_counts().items()}
    valid = counts.get('valid', 0)
    ratios = quality['saved_hand_ratio'].dropna()
    summary = {
        'elapsed_minutes': round((time.perf_counter() - start) / 60, 2),
        'audit_rows': len(inventory), 'total_rows': len(selected),
        'full_audit_selected': len(selected) == len(inventory),
        'status_counts': {str(k): int(v) for k, v in manifest['status'].value_counts().items()},
        'quality_status_counts': counts,
        'valid_count': valid, 'failed_count': len(failed),
        'valid_coverage_percent': round(100 * valid / len(selected), 2),
        'mean_hand_nonzero_ratio': round(float(ratios.mean()), 4) if len(ratios) else None,
        'median_hand_nonzero_ratio': round(float(ratios.median()), 4) if len(ratios) else None,
        'error_count': int((manifest['error'].fillna('') != '').sum()),
        'integrity': {
            'checked_files': int(manifest['status'].isin(['ok', 'skipped_existing']).sum()),
            'missing_npy_count': counts.get('missing_npy', 0),
            'bad_shape_count': counts.get('bad_shape', 0),
            'non_finite_count': counts.get('non_finite', 0),
            'unreadable_npy_count': counts.get('unreadable_npy', 0),
            'zero_hand_count': counts.get('no_hands', 0),
        },
    }
    _write_json(report_dir / 'extraction_health_report.json', summary)
    print('\n=== Extraction Health Summary ===')
    print(json.dumps(summary, indent=2))
    print(f'\nReports saved to: {report_dir}')
    print(f'Feature files saved to: {args.out_dir}')


if __name__ == '__main__':
    main()
