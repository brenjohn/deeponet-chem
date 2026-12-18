#!/usr/bin/env python3
"""Convert a time-major Nelson prepared export to DeepONet rollout arrays."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


SPLIT_NAMES = {'train': 'train', 'val': 'valid', 'test': 'test'}
N_PARAMS = 7
N_SPECIES = 14


def check_hash(path, expected):
    with path.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != expected:
            raise ValueError(f'{path} does not match the prepared export.')


def write_split(raw, split_dir, output, split, records, n_points,
                mean, scale, logged, batch_size):
    ids = np.asarray(records['ids'], dtype=np.int64)
    name = f'{split}.npy'
    pairs = np.load(split_dir / name, mmap_mode='r', allow_pickle=False)
    expected_shape = (len(ids) * (n_points - 1), 2)
    if pairs.shape != expected_shape or pairs.dtype.kind not in 'iu':
        raise ValueError(f'Invalid transition pairs in {name}.')
    pairs = pairs.reshape(len(ids), n_points - 1, 2)

    n_raw_times, n_raw_tracers, n_raw_cols = raw.shape
    flat = raw.reshape(-1, n_raw_cols)
    dataset = np.lib.format.open_memmap(
        output / f'{SPLIT_NAMES[split]}.npy',
        mode='w+',
        dtype=np.float32,
        shape=(len(ids), n_points, N_PARAMS + N_SPECIES),
    )
    raw_indices = []
    for start in range(0, len(ids), batch_size):
        batch = slice(start, start + batch_size)
        transitions = pairs[batch]
        if not np.array_equal(transitions[:, :-1, 1], transitions[:, 1:, 0]):
            raise ValueError(f'Disconnected trajectory in {name}.')

        # Include every current state and the final target exactly once.
        rows = np.concatenate(
            (transitions[:, :, 0], transitions[:, -1:, 1]), axis=1
        )
        times, positions = np.divmod(rows, n_raw_tracers)
        if (np.any(times < 0) or np.any(times >= n_raw_times)
                or np.any(np.diff(times, axis=1) <= 0)
                or np.any(positions != positions[:, :1])):
            raise ValueError(f'Invalid time or tracer ordering in {name}.')
        if not np.array_equal(raw[0, positions[:, 0], 23], ids[batch]):
            raise ValueError(f'Tracer IDs do not match the source in {name}.')

        values = flat[rows, 2:23].astype(np.float64, copy=False)
        values[..., logged] = np.log10(values[..., logged])
        dataset[batch] = (values - mean) / scale
        if not np.isfinite(dataset[batch]).all():
            raise ValueError(f'Nonfinite normalized state in {name}.')
        raw_indices.extend(positions[:, 0].tolist())

    dataset.flush()
    print(f'{SPLIT_NAMES[split]}: {len(ids):,} tracers, '
          f'{n_points} states each')
    return raw_indices


def convert(raw_path, split_dir, output_dir, batch_size):
    if output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {output_dir}')
    with (split_dir / 'split_metadata.json').open(encoding='utf-8') as file:
        prepared = json.load(file)
    identity = prepared['identity']
    preprocessing = identity['preprocessing']
    if (identity['network'] != 'nelson'
            or preprocessing['schema'] != 'nelson_gc_24_v1'):
        raise ValueError('Expected a Nelson 24-column prepared export.')

    raw = np.load(raw_path, mmap_mode='r', allow_pickle=False)
    if raw.ndim != 3 or raw.shape[-1] != 24 or not raw.flags.c_contiguous:
        raise ValueError('Expected a C-order (time, tracer, 24) raw array.')
    check_hash(raw_path, identity['reference_sha256'])
    for name in ('train.npy', 'val.npy', 'test.npy', 'scalers.npz'):
        check_hash(split_dir / name, prepared['hashes'][name])

    splits = prepared['splits']
    counts = set()
    ids = []
    for split in SPLIT_NAMES:
        records = splits[split]
        if len(records['ids']) != len(records['transitions']):
            raise ValueError(f'Incomplete trajectory metadata for {split}.')
        counts.update(records['transitions'])
        ids.extend(records['ids'])
    if len(ids) != len(set(ids)):
        raise ValueError('Tracer IDs must be unique across all splits.')
    if len(counts) != 1 or min(counts) < 1 or not splits['train']['ids']:
        raise ValueError('Expected nonempty training and equal-length chains.')
    n_points = counts.pop() + 1

    scaler_path = split_dir / 'scalers.npz'
    with np.load(scaler_path, allow_pickle=False) as scaler:
        if (str(scaler['training_key']) != prepared['training_key']
                or not np.array_equal(scaler['normalized_columns'],
                                      np.arange(1, 23))):
            raise ValueError('Unexpected scaler for this Nelson export.')
        # The scaler includes time in its first position. DeepONet uses only
        # the seven physical parameters and fourteen species.
        mean = scaler['mean'][1:]
        scale = scaler['scale'][1:]
        logged = np.isin(np.arange(2, 23), scaler['log_columns'])

    manifest = {
        'source': {
            'raw_data': str(raw_path.resolve()),
            'raw_sha256': identity['reference_sha256'],
            'training_key': prepared['training_key'],
            'membership_sha256': identity['membership_sha256'],
            'layout': 'time_tracer',
            'n_params': N_PARAMS,
            'n_species': N_SPECIES,
            'time_policy': identity['time_policy'],
            'feature_names': preprocessing['columns'][2:23],
        },
        'splits': {},
    }
    normalization = {
        'method': 'standard_scaler',
        'scaler_file': 'scalers.npz',
        'mean': mean.tolist(),
        'scale': scale.tolist(),
        'log_feature_indices': np.flatnonzero(logged).tolist(),
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / 'dataset'
        staged.mkdir()
        for split, name in SPLIT_NAMES.items():
            manifest['splits'][f'{name}_inds'] = write_split(
                raw, split_dir, staged, split, splits[split], n_points,
                mean, scale, logged, batch_size,
            )
            manifest['splits'][f'{name}_tracer_ids'] = splits[split]['ids']
        shutil.copyfile(scaler_path, staged / 'scalers.npz')
        for name, contents in (('dataset_manifest.json', manifest),
                               ('metadata.json', normalization)):
            with (staged / name).open('w', encoding='utf-8') as file:
                json.dump(contents, file, indent=2)
                file.write('\n')
        if output_dir.exists():
            raise FileExistsError(
                f'Output directory already exists: {output_dir}'
            )
        staged.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-data', type=Path, required=True,
                        help='Raw Nelson .npy file used to prepare the splits')
    parser.add_argument('--split-dir', type=Path, required=True,
                        help='Prepared directory containing scalers.npz')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New directory for the converted dataset')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Number of tracers converted at a time')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    convert(args.raw_data, args.split_dir, args.output_dir, args.batch_size)


if __name__ == '__main__':
    main()
