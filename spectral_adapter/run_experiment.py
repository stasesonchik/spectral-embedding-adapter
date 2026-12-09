"""CLI for synthetic verification, training on cached embeddings, and inference."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from spectral_adapter import SpectralAdapter, TrainConfig, matrix, positive_ids, retrieval_metrics


SPLITS = ("train", "val", "test")


def synthetic_dataset(seed: int = 42) -> dict[str, np.ndarray]:
    """An intentionally favorable toy problem, not a text retrieval benchmark.

    Queries share signal with their relevant document, but nuisance coordinates
    are independent. A fixed rotation prevents coordinate-based shortcuts.
    All splits contain independently generated documents and queries.
    """
    rng = np.random.default_rng(seed)
    dimension, signal_dim, nuisance_dim = 48, 12, 8
    rotation, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    center = rng.normal(size=dimension) * 0.3
    data = {}
    for split, n_docs, n_queries in (("train", 700, 600), ("val", 250, 160), ("test", 250, 160)):
        docs = rng.normal(scale=0.15, size=(n_docs, dimension))
        queries = rng.normal(scale=0.15, size=(n_queries, dimension))
        ids = rng.choice(n_docs, size=n_queries, replace=False)
        docs[:, :signal_dim] = rng.normal(size=(n_docs, signal_dim))
        queries[:, :signal_dim] = docs[ids, :signal_dim] + rng.normal(scale=0.12, size=(n_queries, signal_dim))
        sl = slice(signal_dim, signal_dim + nuisance_dim)
        docs[:, sl] = rng.normal(scale=3.0, size=(n_docs, nuisance_dim))
        queries[:, sl] = rng.normal(scale=3.0, size=(n_queries, nuisance_dim))
        data[f"{split}_documents"] = (docs @ rotation + center).astype(np.float32)
        data[f"{split}_queries"] = (queries @ rotation + center).astype(np.float32)
        data[f"{split}_positive_ids"] = ids.astype(np.int64)
    return data


def validate_dataset(data: dict[str, np.ndarray]) -> None:
    dimension = None
    for split in SPLITS:
        names = [f"{split}_{suffix}" for suffix in ("documents", "queries", "positive_ids")]
        missing = [name for name in names if name not in data]
        if missing:
            raise ValueError(f"Missing dataset arrays: {missing}")
        docs, queries = matrix(data[names[0]], names[0]), matrix(data[names[1]], names[1])
        if dimension is None:
            dimension = docs.shape[1]
        if queries.shape[1] != dimension or docs.shape[1] != dimension:
            raise ValueError("All splits must use the same embedding dimension and encoder")
        positive_ids(data[names[2]], len(queries), len(docs))


def dataset_hash(data: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(data):
        array = np.ascontiguousarray(data[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def run(args: argparse.Namespace, data: dict[str, np.ndarray], kind: str) -> dict:
    validate_dataset(data)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}; use a new run directory")
    config = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, negatives=args.negatives,
        learning_rate=args.learning_rate, temperature=args.temperature,
        regularization=args.regularization, seed=args.seed,
    )
    config.validate()
    model = SpectralAdapter(args.dim, gamma=args.gamma).fit_pca(data["train_documents"])

    def progress(row: dict) -> None:
        if row["validation"] is not None:
            print(f"epoch={row['epoch']:3d} val_nDCG@10={row['validation']['nDCG@10']:.4f}", flush=True)

    model.fit(
        data["train_queries"], data["train_documents"], data["train_positive_ids"],
        config=config,
        validation=(data["val_queries"], data["val_documents"], data["val_positive_ids"]),
        callback=progress,
    )
    test_q, test_d, test_ids = (data[f"test_{name}"] for name in ("queries", "documents", "positive_ids"))
    methods = {
        "original": lambda x: x,
        "centered_original": lambda x: x - model.mean_,
        "pca": lambda x: model.transform(x, learned=False, gamma=0.0),
        "whitening_with_floor": lambda x: model.transform(x, learned=False, gamma=1.0),
        "fractional_prior": lambda x: model.transform(x, learned=False),
        "learned_spectral": lambda x: model.transform(x),
    }
    scores = {}
    for name, transform in methods.items():
        # All methods are evaluated after the same float32 storage conversion.
        q = np.asarray(transform(test_q), dtype=np.float32)
        d = np.asarray(transform(test_d), dtype=np.float32)
        scores[name] = {
            **retrieval_metrics(q, d, test_ids),
            "dimension": d.shape[1], "document_vector_bytes_float32": d.shape[1] * 4,
            "document_matrix_bytes_float32": d.nbytes,
        }
    model.save(output / "model.npz")
    np.save(output / "test_documents_transformed.npy", model.transform(test_d).astype(np.float32))
    np.save(output / "test_queries_transformed.npy", model.transform(test_q).astype(np.float32))
    weights = np.exp(model.base_log_weights() + model.delta_)
    np.savetxt(
        output / "weights.csv",
        np.column_stack((np.arange(args.dim), model.eigenvalues_, model.delta_, weights)),
        delimiter=",", header="component,eigenvalue,log_correction,weight", comments="",
    )
    if kind == "synthetic":
        np.savez_compressed(output / "dataset.npz", **data)
    report = {
        "schema_version": 1, "data_kind": kind,
        "warning": "Synthetic verification only; not evidence of real semantic retrieval quality." if kind == "synthetic" else "Single-positive evaluation; validate relevance completeness and split independence.",
        "dataset_sha256": dataset_hash(data),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "data_shapes": {key: list(value.shape) for key, value in data.items()},
        "config": {**asdict(config), "n_components": args.dim, "gamma": args.gamma, "eigenvalue_floor": model.eigenvalue_floor},
        "best_epoch": model.best_epoch_, "checkpoint_selection": "validation nDCG@10; earliest best checkpoint",
        "test_metrics": scores,
        "notes": [
            "PCA is fit on training documents only; validation/test statistics do not alter it.",
            "Fixed fractional whitening prior is NOT the adaptive SpecTemp algorithm.",
            "Vector bytes exclude the PCA projection, metadata, encoder, and ANN index overhead.",
            "Training computes in float64; exported vectors and test comparison use float32 storage.",
            "Loss is sampled-negative cross-entropy, not full-corpus cross-entropy.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "history.json").write_text(json.dumps(model.history_, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nData: {kind}; selected epoch: {model.best_epoch_}")
    print(f"{'method':25s} {'dim':>5s} {'Recall@10':>10s} {'nDCG@10':>10s}")
    for name, metrics in scores.items():
        print(f"{name:25s} {metrics['dimension']:5d} {metrics['Recall@10']:10.4f} {metrics['nDCG@10']:10.4f}")
    print(f"\nArtifacts: {output.resolve()}")
    return report


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for command in ("demo", "train"):
        p = sub.add_parser(command)
        p.add_argument("--output", required=True, help="A new or empty output directory")
        p.add_argument("--dim", type=int, default=24)
        p.add_argument("--gamma", type=float, default=0.5)
        p.add_argument("--epochs", type=int, default=60)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--negatives", type=int, default=32)
        p.add_argument("--learning-rate", type=float, default=0.03)
        p.add_argument("--temperature", type=float, default=0.1)
        p.add_argument("--regularization", type=float, default=0.01)
        p.add_argument("--seed", type=int, default=42)
        if command == "train":
            p.add_argument("--data", required=True, help="NPZ with train/val/test arrays")
    p = sub.add_parser("transform")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True, help="NPY matrix from the same encoder")
    p.add_argument("--output", required=True, help="Destination NPY file")
    return root


def main() -> None:
    command_parser = parser()
    args = command_parser.parse_args()
    try:
        if args.command == "demo":
            run(args, synthetic_dataset(args.seed), "synthetic")
        elif args.command == "train":
            with np.load(args.data, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            run(args, data, "user_supplied_embeddings")
        else:
            model = SpectralAdapter.load(args.model)
            vectors = model.transform(np.load(args.input, allow_pickle=False)).astype(np.float32)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as handle:
                np.save(handle, vectors)
            print(f"Saved {vectors.shape} vectors to {output.resolve()}")
    except (ValueError, RuntimeError, OSError, KeyError, FloatingPointError) as error:
        command_parser.error(str(error))


if __name__ == "__main__":
    main()

