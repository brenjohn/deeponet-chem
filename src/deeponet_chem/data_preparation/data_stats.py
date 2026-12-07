#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 15:23:14 2026

@author: jbrennan
"""

import numpy as np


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
