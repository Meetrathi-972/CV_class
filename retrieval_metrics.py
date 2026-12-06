"""Compute text-to-image retrieval metrics from labeled embedding arrays."""
import argparse
import json

import numpy as np


def metrics(queries, gallery, query_ids, gallery_ids):
    queries = np.asarray(queries, dtype=float)
    gallery = np.asarray(gallery, dtype=float)
    query_ids = np.asarray(query_ids).reshape(-1)
    gallery_ids = np.asarray(gallery_ids).reshape(-1)
    if queries.ndim != 2 or gallery.ndim != 2 or queries.shape[1] != gallery.shape[1]:
        raise ValueError("Embedding matrices must have the same feature dimension.")
    if not len(queries) or not len(gallery) or not queries.shape[1]:
        raise ValueError("Both embedding matrices must be nonempty.")
    if len(queries) != len(query_ids) or len(gallery) != len(gallery_ids):
        raise ValueError("Each embedding row needs one identity label.")
    if not np.isfinite(queries).all() or not np.isfinite(gallery).all():
        raise ValueError("Embeddings must be finite.")

    def normalized(values):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.where(norms == 0, 1, norms)

    gallery = normalized(gallery)
    hits = {1: 0, 5: 0, 10: 0}
    precisions = []
    for query, identity in zip(normalized(queries), query_ids):
        order = np.argsort(-(gallery @ query), kind="stable")
        ranks = np.flatnonzero(gallery_ids[order] == identity) + 1
        for k in hits:
            hits[k] += bool(len(ranks) and ranks[0] <= k)
        precisions.append(float(np.mean(np.arange(1, len(ranks) + 1) / ranks)) if len(ranks) else 0.0)
    return {**{f"recall@{k}": count / len(queries) for k, count in hits.items()},
            "mAP": float(np.mean(precisions))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", nargs="?", help="NPZ with queries, gallery, query_ids, gallery_ids")
    args = parser.parse_args()
    try:
        if args.embeddings:
            with np.load(args.embeddings, allow_pickle=False) as data:
                result = metrics(data["queries"], data["gallery"], data["query_ids"], data["gallery_ids"])
        else:
            result = metrics([[1, 0], [0, 1]], [[1, 0], [0, 1], [0.8, 0.2]],
                             ["one", "two"], ["one", "two", "one"])
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
