"""Run reproducible exact-retrieval spectral-compression experiments on BEIR."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np

from beir_data import SPLITS, file_hash, load_beir_dataset
from spectral_adapter import Qrels, SpectralAdapter, TrainConfig, retrieval_metrics


def _load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = {"documents", "queries", "document_ids", "query_ids", "metadata"}
        if not required.issubset(archive.files):
            raise ValueError(f"Embedding cache lacks keys: {sorted(required - set(archive.files))}")
        cache = {key: np.array(archive[key]) for key in required - {"metadata"}}
        cache["metadata"] = json.loads(str(archive["metadata"].item()))
    documents, queries = cache["documents"], cache["queries"]
    if documents.ndim != 2 or queries.ndim != 2 or documents.shape[1] != queries.shape[1]:
        raise ValueError("Invalid embedding cache shapes")
    if documents.dtype != np.float32 or queries.dtype != np.float32:
        raise ValueError("Embedding cache must use float32 storage")
    if len(cache["document_ids"]) != len(documents) or len(cache["query_ids"]) != len(queries):
        raise ValueError("Embedding ids do not match vector rows")
    return cache


def _split_data(dataset, cache: dict, split: str) -> tuple[np.ndarray, Qrels, list[str]]:
    document_ids = cache["document_ids"].astype(str).tolist()
    cached_query_ids = cache["query_ids"].astype(str).tolist()
    query_ids, qrels = dataset.qrels_for_ids(split, cached_query_ids, document_ids)
    query_index = {value: index for index, value in enumerate(cached_query_ids)}
    embeddings = cache["queries"][[query_index[value] for value in query_ids]]
    return embeddings, qrels, query_ids


def _score(model, queries, documents, qrels, gamma=None, learned=False):
    transformed_queries = model.transform(queries, learned=learned, gamma=gamma)
    transformed_documents = model.transform(documents, learned=learned, gamma=gamma)
    return retrieval_metrics(
        transformed_queries.astype(np.float32), transformed_documents.astype(np.float32),
        qrels, ks=(10,),
    )


def _storage(dimension: int, n_documents: int, n_queries: int) -> dict[str, int]:
    return {
        "dimension": dimension,
        "bytes_per_vector_float32": dimension * 4,
        "document_vectors_bytes_float32": n_documents * dimension * 4,
        "query_vectors_bytes_float32": n_queries * dimension * 4,
    }


def _write_weights(path: Path, model: SpectralAdapter) -> None:
    weights = np.exp(model.base_log_weights() + model.delta_)
    np.savetxt(
        path,
        np.column_stack((np.arange(model.n_components), model.eigenvalues_, model.delta_, weights)),
        delimiter=",", header="component,eigenvalue,log_correction,weight", comments="",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nfcorpus", "fiqa"), default="nfcorpus")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--gamma-grid", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--regularization-grid", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--negatives", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-log-correction", type=float, default=4.0)
    parser.add_argument("--eigenvalue-floor", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}")
    if any(dimension < 1 for dimension in args.dimensions):
        parser.error("dimensions must be positive")
    if any(not 0 < gamma < 1 for gamma in args.gamma_grid):
        parser.error("gamma-grid is reserved for partial whitening values strictly between 0 and 1")
    output.mkdir(parents=True, exist_ok=True)
    total_started = time.perf_counter()
    load_started = time.perf_counter()
    cache_path = Path(args.embeddings)
    cache = _load_cache(cache_path)
    if cache["metadata"].get("dataset") != args.dataset:
        parser.error("Embedding cache dataset does not match --dataset")
    dataset = load_beir_dataset(args.dataset, args.dataset_dir)
    if cache["metadata"].get("dataset_source_sha256") != dataset.source_sha256:
        parser.error("Embedding cache was built from different dataset files")
    documents = cache["documents"]
    if max(args.dimensions) > documents.shape[1]:
        parser.error("A requested dimension exceeds the encoder dimension")
    split_data = {split: _split_data(dataset, cache, split) for split in SPLITS}
    if any(len(split_data[split][0]) == 0 for split in SPLITS):
        parser.error("Every split must retain at least one query")
    load_seconds = time.perf_counter() - load_started

    train_queries, train_qrels, _ = split_data["train"]
    dev_queries, dev_qrels, _ = split_data["dev"]
    test_queries, test_qrels, _ = split_data["test"]
    results = {}
    timings = {"load_data_and_cache": load_seconds}
    selected = {}

    for dimension in args.dimensions:
        print(f"\n=== k={dimension} ===", flush=True)
        dimension_started = time.perf_counter()
        pca_started = time.perf_counter()
        base_model = SpectralAdapter(
            dimension, gamma=args.gamma_grid[0], eigenvalue_floor=args.eigenvalue_floor
        ).fit_pca(documents)
        pca_seconds = time.perf_counter() - pca_started

        gamma_dev = {}
        gamma_started = time.perf_counter()
        for gamma in args.gamma_grid:
            metrics = _score(base_model, dev_queries, documents, dev_qrels, gamma=gamma)
            gamma_dev[str(gamma)] = metrics
            print(f"gamma={gamma:g} dev nDCG@10={metrics['nDCG@10']:.4f}", flush=True)
        selected_gamma = max(args.gamma_grid, key=lambda value: gamma_dev[str(value)]["nDCG@10"])
        gamma_seconds = time.perf_counter() - gamma_started

        candidates = []
        training_seconds = 0.0
        for regularization in args.regularization_grid:
            model = deepcopy(base_model)
            model.gamma = selected_gamma
            config = TrainConfig(
                epochs=args.epochs, eval_every=args.eval_every, batch_size=args.batch_size,
                negatives=args.negatives, learning_rate=args.learning_rate,
                temperature=args.temperature, regularization=regularization, seed=args.seed,
                max_log_correction=args.max_log_correction,
            )
            candidate_started = time.perf_counter()
            model.fit(
                train_queries, documents, train_qrels, config,
                validation=(dev_queries, documents, dev_qrels),
            )
            elapsed = time.perf_counter() - candidate_started
            training_seconds += elapsed
            dev_metrics = _score(model, dev_queries, documents, dev_qrels, learned=True)
            candidates.append((dev_metrics["nDCG@10"], regularization, model, dev_metrics, elapsed))
            print(
                f"reg={regularization:g} epoch={model.best_epoch_} "
                f"dev nDCG@10={dev_metrics['nDCG@10']:.4f}", flush=True,
            )
        _, selected_regularization, learned_model, learned_dev, _ = max(
            candidates, key=lambda item: (item[0], -item[1])
        )

        test_started = time.perf_counter()
        # This is the first access to test labels for this fully selected k.
        raw_test = retrieval_metrics(test_queries, documents, test_qrels, ks=(10,))
        raw_storage = _storage(documents.shape[1], len(documents), len(test_queries))
        compressed_storage = _storage(dimension, len(documents), len(test_queries))
        method_metrics = {
            "original": {**raw_test, **raw_storage},
            "pca": {**_score(base_model, test_queries, documents, test_qrels, gamma=0.0),
                    **compressed_storage},
            "whitening": {**_score(base_model, test_queries, documents, test_qrels, gamma=1.0),
                          **compressed_storage},
            "partial_whitening_dev_selected": {
                **_score(base_model, test_queries, documents, test_qrels, gamma=selected_gamma),
                **compressed_storage, "gamma": selected_gamma,
            },
            "learned_spectral": {
                **_score(learned_model, test_queries, documents, test_qrels, learned=True),
                **compressed_storage, "gamma_prior": selected_gamma,
                "regularization": selected_regularization, "best_epoch": learned_model.best_epoch_,
            },
        }
        test_seconds = time.perf_counter() - test_started
        run_dir = output / f"k{dimension}"
        run_dir.mkdir()
        learned_model.save(run_dir / "model.npz")
        _write_weights(run_dir / "weights.csv", learned_model)
        (run_dir / "history.json").write_text(
            json.dumps(learned_model.history_, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        candidate_summary = [
            {
                "regularization": regularization, "dev_metrics": metrics,
                "best_epoch": model.best_epoch_, "training_seconds": elapsed,
            }
            for _, regularization, model, metrics, elapsed in candidates
        ]
        results[str(dimension)] = {
            "dev_gamma_grid": gamma_dev,
            "learned_candidates": candidate_summary,
            "test_metrics": method_metrics,
        }
        selected[str(dimension)] = {
            "gamma": selected_gamma, "regularization": selected_regularization,
            "best_epoch": learned_model.best_epoch_, "dev_metrics": learned_dev,
        }
        timings[str(dimension)] = {
            "pca": pca_seconds, "partial_gamma_search": gamma_seconds,
            "learned_training_all_regularizations": training_seconds,
            "test_evaluation_all_methods": test_seconds,
            "total": time.perf_counter() - dimension_started,
        }

    config = {
        "dimensions": args.dimensions, "gamma_grid": args.gamma_grid,
        "regularization_grid": args.regularization_grid, "epochs": args.epochs,
        "eval_every": args.eval_every, "batch_size": args.batch_size,
        "negatives": args.negatives, "learning_rate": args.learning_rate,
        "temperature": args.temperature, "max_log_correction": args.max_log_correction,
        "eigenvalue_floor": args.eigenvalue_floor, "seed": args.seed,
    }
    report = {
        "schema_version": 2, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset, "dataset_dir": str(Path(args.dataset_dir).resolve()),
        "dataset_source_sha256": dataset.source_sha256,
        "embedding_cache": {
            "path": str(cache_path.resolve()), "sha256": file_hash(cache_path),
            "metadata": cache["metadata"],
        },
        "protocol": {
            "pca_fit": "all cached corpus documents, without qrels; shared corpus is transductive unlabeled data",
            "training": "train qrels only; one positive sampled per query per epoch proportional to grade; all known positives excluded from negatives",
            "selection": "partial-whitening gamma and learned regularization/epoch selected by dev nDCG@10",
            "test": "test qrels used only after selection; exact cosine over full cached corpus",
            "metrics": "graded nDCG@10 with 2^grade-1 gains; Recall@10 treats every positive grade as relevant",
            "warning": "A cache with max_documents is a label-informed smoke subset and must not support quality claims.",
        },
        "split_statistics": {
            split: {
                "queries": len(split_data[split][0]),
                "positive_judgments": len(split_data[split][1].indices),
                "grade_counts": {
                    str(int(value)): int(count)
                    for value, count in zip(*np.unique(split_data[split][1].scores, return_counts=True))
                },
            }
            for split in SPLITS
        },
        "config": config, "selected_by_dev": selected, "results": results,
        "timing_seconds": {**timings, "total": time.perf_counter() - total_started},
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "memory_accounting": "Reported byte counts include float32 vectors only, not model/PCA metadata, score matrices, Python objects, or process RSS.",
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("\nTest summary", flush=True)
    for dimension in args.dimensions:
        for method, metrics in results[str(dimension)]["test_metrics"].items():
            print(
                f"k={dimension:3d} {method:32s} "
                f"nDCG@10={metrics['nDCG@10']:.4f} Recall@10={metrics['Recall@10']:.4f}",
                flush=True,
            )
    print(f"Artifacts: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
