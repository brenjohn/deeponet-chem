#!/usr/bin/env bash
set -e

echo Generating data splits
python ../../scripts/generate_data_splits.py --config=R0.1_splits_config.toml
python ../../scripts/generate_data_splits.py --config=R0.025_splits_config.toml

echo Computing training summary stats
python ../../scripts/compute_dataset_stats.py --config=R0.1_stats_config.toml
python ../../scripts/compute_dataset_stats.py --config=R0.025_stats_config.toml

echo Combining summary stats
python ../../scripts/combine_dataset_stats.py --config=combine_config.toml

echo Creating training sets
python ../../scripts/prepare_datasets.py --config=R0.1_prepare_config.toml
python ../../scripts/prepare_datasets.py --config=R0.025_prepare_config.toml
