#!/usr/bin/env bash
set -e

echo Generating data splits
python ../../scripts/generate_data_splits.py --config=splits_config.toml

echo Computing training summary stats
python ../../scripts/compute_dataset_stats.py --config=stats_config.toml

echo Creating training sets
python ../../scripts/prepare_datasets.py --config=prepare_config.toml
