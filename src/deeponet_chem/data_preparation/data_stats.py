#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:23:14 2026

@author: jbrennan
"""

import json
import numpy as np

from pathlib import Path


def compute_dataset_stats(config):
    
    paths      = config['paths']
    output_dir = Path(paths['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_path = paths['manifest']
    with open(manifest_path) as file:
        manifest = json.load(file)
        source   = manifest['source']
        splits   = manifest['splits']
        
    rows_per_tracer = source['rows_per_tracer']
    chem_per_hydro  = source['chem_per_hydro']
    n_params        = source['n_params']
    n_species       = source['n_species']
    num_features    = n_params + n_species
    
    # keep hydro steps and param/species features only.
    tracer_path = Path(paths['benchmark_root']) / source['raw_data']
    tracer_data = np.load(tracer_path, mmap_mode="r")
    tracer_data = tracer_data.reshape(
        (-1, rows_per_tracer, tracer_data.shape[-1])
    )
    tracer_data = tracer_data[:, ::chem_per_hydro, 2 : 2 + num_features]
    
    train_inds = np.asarray(splits["train_inds"], dtype=np.intp)
    
    summary_stats = compute_stats(
        tracer_data, train_inds, n_params, n_species
    )

    with open(output_dir / 'summary_stats.json', 'w') as file:
        json.dump(summary_stats, file, indent = 2)


def compute_stats(
        tracer_data, train_inds, n_params, n_species, batch_size=32
    ):
    """Compute raw and log10 statistics in one pass over training batches."""
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if len(train_inds) == 0 or tracer_data.shape[1] == 0:
        raise ValueError("Cannot compute statistics without training rows.")
    
    num_features = n_params + n_species
    lower = np.full(num_features, np.inf)
    upper = np.full(num_features, -np.inf)
    row_counts = []
    raw_summaries = []
    log_summaries = []

    for start in range(0, len(train_inds), batch_size):
        indices = train_inds[start : start + batch_size]
        batch = np.ascontiguousarray(
            tracer_data[indices].reshape(-1, num_features).T,
            dtype=np.float64,
        )
        if not np.isfinite(batch).all() or (batch <= 0).any():
            raise ValueError(
                "Training features must be finite and positive for log10."
            )

        np.minimum(lower, batch.min(axis=1), out=lower)
        np.maximum(upper, batch.max(axis=1), out=upper)
        row_counts.append(batch.shape[1])
        raw_summaries.append(summarize(batch))
        np.log10(batch, out=batch)
        log_summaries.append(summarize(batch))

    means, sigma = combine(raw_summaries, row_counts)
    means_log, sigma_log = combine(log_summaries, row_counts)
    return {
        "p_min"     : [float(value) for value in lower[:n_params]],
        "p_max"     : [float(value) for value in upper[:n_params]],
        "p_mu"      : [float(value) for value in means[:n_params]],
        "p_std"     : [float(value) for value in sigma[:n_params]],
        "y_min"     : [float(value) for value in lower[n_params:]],
        "y_max"     : [float(value) for value in upper[n_params:]],
        "y_mu"      : [float(value) for value in means[n_params:]],
        "y_std"     : [float(value) for value in sigma[n_params:]],
        "p_mu_log"  : [float(value) for value in means_log[:n_params]],
        "p_std_log" : [float(value) for value in sigma_log[:n_params]],
        "y_mu_log"  : [float(value) for value in means_log[n_params:]],
        "y_std_log" : [float(value) for value in sigma_log[n_params:]],
        "num_samples" : sum(row_counts)
    }


def summarize(batch):
    return batch.mean(axis=1), batch.var(axis=1)


def combine(summaries, row_counts):
    batch_means, batch_variances = np.asarray(summaries).swapaxes(0, 1)
    mean = np.average(batch_means, axis=0, weights=row_counts)
    # Include the variation between batch means.
    variance = np.average(
        batch_variances + (batch_means - mean) ** 2,
        axis=0,
        weights=row_counts,
    )
    return mean, np.sqrt(variance)


def combine_dataset_stats(config):
    """Combine summaries weighted by the number of samples they have.
    """
    paths = config['paths']
    stats_files = [Path(path) for path in paths['stats_files']]
    output_path = Path(paths['output_dir']) / 'summary_stats.json'

    if not stats_files:
        raise ValueError("At least one summary stats file is required.")
    if output_path.resolve() in [path.resolve() for path in stats_files]:
        raise ValueError("Output summary must be separate from the inputs.")

    summaries = []
    row_counts = []
    for path in stats_files:
        with open(path) as file:
            summary = json.load(file)

        count = summary['num_samples']
        summaries.append(summary)
        row_counts.append(count)

    combined = {'num_samples': sum(row_counts)}
    stat_names = ('min', 'max', 'mu', 'std', 'mu_log', 'std_log')
    for prefix in ('p', 'y'):
        values = np.asarray([
            [summary[f'{prefix}_{name}'] for summary in summaries]
            for name in stat_names
        ], dtype=np.float64)
        if values.ndim != 3:
            raise ValueError(f"Expected matching feature lists for {prefix}.")

        lower, upper, means, stds, means_log, stds_log = values
        mean, std = combine(np.stack((means, stds ** 2), axis=1), row_counts)
        mean_log, std_log = combine(
            np.stack((means_log, stds_log ** 2), axis=1), row_counts
        )

        combined[f'{prefix}_min']     = lower.min(axis=0).tolist()
        combined[f'{prefix}_max']     = upper.max(axis=0).tolist()
        combined[f'{prefix}_mu']      = mean.tolist()
        combined[f'{prefix}_std']     = std.tolist()
        combined[f'{prefix}_mu_log']  = mean_log.tolist()
        combined[f'{prefix}_std_log'] = std_log.tolist()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as file:
        json.dump(combined, file, indent = 2)
