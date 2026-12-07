# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 5: Cluster elements within each phase via volume-weighted K-means (ptn_idx.csv)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from mes_common import (
    read_element_concentration_csv,
    read_partition_settings,
    write_partition_csv,
)


def weighted_kmeans(
    features: np.ndarray,
    volumes: np.ndarray,
    num_clusters: int,
    seed: int,
    max_iter: int = 1000,
) -> np.ndarray:
    """Partition elements using volume-weighted K-means++ initialization and Lloyd iterations."""
    if num_clusters == 1:
        return np.zeros(len(features), dtype=int)
    if num_clusters > len(features):
        raise ValueError(f"Cannot create {num_clusters} partitions from only {len(features)} elements.")

    rng = np.random.default_rng(seed)
    # Volume-weighted K-means++ seeding.
    centers = [features[rng.choice(len(features), p=volumes / volumes.sum())]]
    min_sq_dist = np.full(len(features), np.inf)
    for _ in range(1, num_clusters):
        dist_to_latest = cdist(features, centers[-1][None, :], metric="sqeuclidean")[:, 0]
        min_sq_dist = np.minimum(min_sq_dist, dist_to_latest)
        probs = min_sq_dist * volumes
        if probs.sum() == 0.0:
            raise ValueError("Phase has fewer distinct elastic concentration features than requested partitions.")
        centers.append(features[rng.choice(len(features), p=probs / probs.sum())])

    # Volume-weighted Lloyd iterations until assignments stabilize.
    previous_labels: np.ndarray | None = None
    for _ in range(max_iter):
        labels = cdist(features, centers, metric="sqeuclidean").argmin(axis=1)
        if np.array_equal(labels, previous_labels):
            return labels
        cluster_vol = np.bincount(labels, weights=volumes, minlength=num_clusters)
        if np.any(cluster_vol == 0.0):
            raise ValueError("Volume-weighted K-means produced an empty partition.")
        weighted_sum = np.zeros((num_clusters, features.shape[1]), dtype=float)
        np.add.at(weighted_sum, labels, volumes[:, None] * features)
        centers = weighted_sum / cluster_vol[:, None]
        previous_labels = labels

    raise ValueError(f"Volume-weighted K-means did not converge within {max_iter} iterations.")


def run(e_gpt_path: Path, ptn_path: Path, output_path: Path) -> None:
    """Cluster each material phase independently and write ptn_idx.csv."""
    elements, phases, volumes, features = read_element_concentration_csv(e_gpt_path)
    settings = read_partition_settings(ptn_path)

    if set(settings.partitions) != set(phases):
        raise ValueError("Phase tags in PTN.json do not match those in e_gpt.csv.")

    partitions = np.empty(len(elements), dtype=int)
    offset = 0
    for phase_tag, count in sorted(settings.partitions.items()):
        mask = phases == phase_tag
        raw_labels = weighted_kmeans(features[mask], volumes[mask], count, settings.random_seed)
        # Canonicalize cluster IDs by order of first element appearance for deterministic numbering.
        _, first_occ = np.unique(raw_labels, return_index=True)
        canonical = np.empty(count, dtype=int)
        canonical[np.argsort(first_occ)] = np.arange(1, count + 1) + offset
        partitions[mask] = canonical[raw_labels]
        offset += count

    write_partition_csv(output_path, elements, phases, partitions, volumes)
    print(f"Partitioned {len(elements)} elements into {offset} blocks -> {output_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e-gpt", type=Path, required=True, help="Input concentration CSV (e_gpt.csv)")
    parser.add_argument("--ptn", type=Path, required=True, help="Input partition settings JSON (PTN.json)")
    parser.add_argument("--output", type=Path, required=True, help="Output partition CSV (ptn_idx.csv)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args.e_gpt, args.ptn, args.output)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"05_partition: {exc}") from exc


if __name__ == "__main__":
    main()
