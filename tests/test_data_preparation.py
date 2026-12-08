#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 7 09:35:00 2026

@author: jbrennan

Integration tests for the fixed-step data preparation pipeline.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deeponet_chem.data_preparation import compute_dataset_stats
from deeponet_chem.data_preparation import generate_splits
from deeponet_chem.data_preparation import prepare_datasets


def _write_mock_benchmark(data_dir):
    """Write four tracers with two hydro points and one chemistry row each."""
    hydro_log_values = np.array([
        [[0, -3, -7], [1, -2, -5]],
        [[1, -1, -6], [2, -1, -1]],
        [[2, -2, -2], [3, -3, -5]],
        [[3, -1, -4], [4, 0, -3]],
    ])
    raw = np.zeros((4, 3, 6))
    raw[:, :, 0] = np.arange(4)[:, None]
    raw[:, :, 1] = np.arange(3)
    raw[:, :, 5] = np.arange(100, 104)[:, None]
    raw[:, ::2, 2:5] = 10.0 ** hydro_log_values
    # Large chemistry values make a missed stride visible in the stats.
    raw[:, 1, 2:5] = 1e8

    raw_path = data_dir / 'mock_benchmark.npy'
    metadata_path = data_dir / 'mock_benchmark.toml'
    np.save(raw_path, raw.reshape(-1, raw.shape[-1]))
    metadata_path.write_text(
        'rows_per_tracer = 3\n'
        'chem_per_hydro = 2\n'
        'n_params = 1\n'
        'n_species = 2\n'
        'density_col_idx = 2\n'
        'tracer_id_col_idx = 5\n',
        encoding='utf-8',
    )
    return raw_path, metadata_path


class TestDataPreparation(unittest.TestCase):

    def test_prepare_single_benchmark(self):
        """Check splits, training statistics, and normalized output files."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            raw_path, metadata_path = _write_mock_benchmark(data_dir)
            output_dir = data_dir / 'prepared'
            paths = {'benchmark_root': data_dir, 'output_dir': output_dir}
            generate_splits({
                'paths': paths | {
                    'raw_data': raw_path.name,
                    'metadata': metadata_path.name,
                },
                'split_parameters': {
                    'num_bins': 1,
                    'train_ratio': 0.5,
                    'valid_ratio': 0.25,
                    'seed': 42,
                },
            })

            manifest_path = output_dir / 'dataset_manifest.json'
            with manifest_path.open(encoding='utf-8') as file:
                splits = json.load(file)['splits']
            train_inds = splits['train_inds']
            valid_inds = splits['valid_inds']
            test_inds = splits['test_inds']
            split_sizes = (len(train_inds), len(valid_inds), len(test_inds))
            self.assertEqual(split_sizes, (2, 1, 1))
            self.assertCountEqual(
                train_inds + valid_inds + test_inds, range(4)
            )

            dataset_paths = paths | {'manifest': manifest_path}
            compute_dataset_stats({'paths': dataset_paths})
            stats_path = output_dir / 'summary_stats.json'
            with stats_path.open(encoding='utf-8') as file:
                stats = json.load(file)

            # Compare the saved stats to the raw hydro rows of the train split.
            raw = np.load(raw_path).reshape(4, 3, 6)
            hydro_features = raw[:, (0, 2), 2:5]
            training_rows = hydro_features[train_inds].reshape(-1, 3)
            log_training_rows = np.log10(training_rows)
            lower = training_rows.min(axis=0)
            upper = training_rows.max(axis=0)
            self.assertEqual(stats['num_samples'], len(training_rows))
            expected_stats = {
                'min': lower,
                'max': upper,
                'mu': training_rows.mean(axis=0),
                'std': training_rows.std(axis=0),
                'mu_log': log_training_rows.mean(axis=0),
                'std_log': log_training_rows.std(axis=0),
            }
            for name, expected in expected_stats.items():
                np.testing.assert_allclose(
                    stats[f'p_{name}'] + stats[f'y_{name}'], expected
                )

            prepare_datasets({
                'paths': dataset_paths | {'summary_stats': stats_path},
                'normalization': {'method': 'log_minmax'},
            })

            log_lower = np.log10(lower)
            log_range = np.log10(upper) - log_lower + 1e-8
            split_indices = {
                'train': train_inds, 'valid': valid_inds, 'test': test_inds
            }
            for split, indices in split_indices.items():
                with self.subTest(split=split):
                    dataset = np.load(output_dir / f'{split}.npy')
                    self.assertEqual(dataset.shape, (len(indices), 2, 3))
                    self.assertEqual(dataset.dtype, np.float32)
                    log_values = np.log10(hydro_features[indices])
                    expected = 2 * (log_values - log_lower) / log_range - 1
                    np.testing.assert_allclose(dataset, expected, atol=1e-7)

            with (output_dir / 'metadata.json').open(encoding='utf-8') as file:
                metadata = json.load(file)
            self.assertEqual(metadata['method'], 'log_minmax')
            self.assertEqual(metadata['training_stats'], stats)


if __name__ == '__main__':
    unittest.main()
