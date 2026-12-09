"""Train a regularized diagonal metric in a fixed PCA basis using NumPy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence
import json

import numpy as np


def matrix(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def positive_ids(value: np.ndarray, n_queries: int, n_documents: int) -> np.ndarray:
    ids = np.asarray(value)
    if ids.shape != (n_queries,) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("positive_ids must be a 1D integer array, one id per query")
    if np.any(ids < 0) or np.any(ids >= n_documents):
        raise ValueError("positive_ids contain an out-of-range document index")
    return ids.astype(np.int64)


@dataclass(frozen=True)
class Qrels:
    """Sparse graded relevance judgments in CSR form.

    Positive scores denote relevant documents. Indices within each query are
    sorted and unique, which also makes negative sampling deterministic for a
    fixed random seed.
    """

    indptr: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    n_documents: int

    def __post_init__(self) -> None:
        indptr = np.asarray(self.indptr, dtype=np.int64)
        indices = np.asarray(self.indices, dtype=np.int64)
        scores = np.asarray(self.scores, dtype=np.float64)
        if indptr.ndim != 1 or len(indptr) < 2 or indptr[0] != 0:
            raise ValueError("qrels indptr must start at zero and describe at least one query")
        if np.any(np.diff(indptr) < 0) or indptr[-1] != len(indices):
            raise ValueError("qrels indptr is inconsistent with indices")
        if indices.shape != scores.shape or indices.ndim != 1:
            raise ValueError("qrels indices and scores must be matching 1D arrays")
        if self.n_documents < 1 or np.any(indices < 0) or np.any(indices >= self.n_documents):
            raise ValueError("qrels contain an out-of-range document index")
        if not np.isfinite(scores).all() or np.any(scores <= 0):
            raise ValueError("qrels scores must be finite and positive")
        for query in range(len(indptr) - 1):
            row = indices[indptr[query] : indptr[query + 1]]
            if len(row) == 0:
                raise ValueError("every query must have at least one relevant document")
            if np.any(np.diff(row) <= 0):
                raise ValueError("qrels document indices must be sorted and unique per query")
        object.__setattr__(self, "indptr", indptr)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "scores", scores)

    @property
    def n_queries(self) -> int:
        return len(self.indptr) - 1

    def row(self, query: int) -> tuple[np.ndarray, np.ndarray]:
        start, stop = self.indptr[query : query + 2]
        return self.indices[start:stop], self.scores[start:stop]

    @classmethod
    def from_mappings(
        cls, rows: Sequence[Mapping[int, float]], n_documents: int
    ) -> Qrels:
        indptr = [0]
        indices: list[int] = []
        scores: list[float] = []
        for row in rows:
            positive = sorted((int(index), float(score)) for index, score in row.items() if score > 0)
            indices.extend(index for index, _ in positive)
            scores.extend(score for _, score in positive)
            indptr.append(len(indices))
        return cls(np.array(indptr), np.array(indices), np.array(scores), n_documents)


def as_qrels(
    value: np.ndarray | Qrels, n_queries: int, n_documents: int
) -> Qrels:
    if isinstance(value, Qrels):
        if value.n_queries != n_queries or value.n_documents != n_documents:
            raise ValueError("qrels dimensions do not match queries and documents")
        return value
    ids = positive_ids(value, n_queries, n_documents)
    return Qrels(
        np.arange(n_queries + 1), ids.copy(), np.ones(n_queries), n_documents
    )


def unit_vectors(value: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(value, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= np.finfo(np.float64).tiny):
        raise ValueError("Cosine similarity is undefined for zero or invalid vectors")
    return value / norms


def retrieval_metrics(
    queries: np.ndarray,
    documents: np.ndarray,
    relevant: np.ndarray | Qrels,
    ks: tuple[int, ...] = (1, 5, 10),
    batch_size: int = 128,
) -> dict[str, float]:
    """Exact cosine retrieval against complete, optionally graded qrels.

    nDCG uses exponential gains ``2**grade - 1``. Recall treats every positive
    grade as relevant. Ties are broken by ascending document index. Query
    batching limits peak score-matrix memory; this is a reference evaluator.
    """
    q = unit_vectors(matrix(queries, "queries"))
    d = unit_vectors(matrix(documents, "documents"))
    if q.shape[1] != d.shape[1]:
        raise ValueError("Query and document dimensions differ")
    judgments = as_qrels(relevant, len(q), len(d))
    if batch_size < 1 or not ks or any(k < 1 for k in ks):
        raise ValueError("batch_size and all cutoffs must be positive")
    max_k = min(max(ks), len(d))
    totals = {k: {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0} for k in ks}
    document_ids = np.arange(len(d))
    for start in range(0, len(q), batch_size):
        scores = q[start : start + batch_size] @ d.T
        for local, query_scores in enumerate(scores):
            query = start + local
            relevant_ids, grades = judgments.row(query)
            ranking = np.lexsort((document_ids, -query_scores))[:max_k]
            grade_by_id = dict(zip(relevant_ids.tolist(), grades.tolist()))
            ranked_grades = np.array([grade_by_id.get(int(index), 0.0) for index in ranking])
            ideal = np.sort(grades)[::-1]
            for k in ks:
                cutoff = min(k, len(d))
                found = ranked_grades[:cutoff] > 0
                totals[k]["recall"] += float(found.sum() / len(relevant_ids))
                if found.any():
                    totals[k]["mrr"] += 1.0 / (int(np.flatnonzero(found)[0]) + 1)
                discounts = np.log2(np.arange(2, cutoff + 2))
                dcg = np.sum((np.exp2(ranked_grades[:cutoff]) - 1) / discounts)
                ideal_len = min(cutoff, len(ideal))
                ideal_dcg = np.sum(
                    (np.exp2(ideal[:ideal_len]) - 1)
                    / np.log2(np.arange(2, ideal_len + 2))
                )
                totals[k]["ndcg"] += float(dcg / ideal_dcg)
    result = {}
    for k in ks:
        result[f"Recall@{k}"] = totals[k]["recall"] / len(q)
        result[f"MRR@{k}"] = totals[k]["mrr"] / len(q)
        result[f"nDCG@{k}"] = totals[k]["ndcg"] / len(q)
    return result


def sample_negatives(
    rng: np.random.Generator, positives: np.ndarray, n_documents: int, count: int
) -> np.ndarray:
    """Sample with replacement, excluding each query's single known positive."""
    if n_documents < 2 or count < 1:
        raise ValueError("Negative sampling needs >=2 documents and >=1 negative")
    samples = rng.integers(0, n_documents - 1, size=(len(positives), count))
    return samples + (samples >= positives[:, None])


def sample_negatives_excluding_qrels(
    rng: np.random.Generator, qrels: Qrels, query_ids: np.ndarray, count: int
) -> np.ndarray:
    """Uniformly sample negatives while excluding every known positive."""
    query_ids = np.asarray(query_ids, dtype=np.int64)
    if query_ids.ndim != 1 or np.any(query_ids < 0) or np.any(query_ids >= qrels.n_queries):
        raise ValueError("query_ids contain an invalid query index")
    if count < 1:
        raise ValueError("count must be positive")
    result = np.empty((len(query_ids), count), dtype=np.int64)
    for row, query in enumerate(query_ids):
        positives, _ = qrels.row(int(query))
        if len(positives) >= qrels.n_documents:
            raise ValueError("negative sampling is impossible when all documents are positive")
        filled = 0
        while filled < count:
            candidates = rng.integers(0, qrels.n_documents, size=max(4, 2 * (count - filled)))
            candidates = candidates[~np.isin(candidates, positives, assume_unique=False)]
            take = min(len(candidates), count - filled)
            result[row, filled : filled + take] = candidates[:take]
            filled += take
    return result


def sample_positive_documents(rng: np.random.Generator, qrels: Qrels) -> np.ndarray:
    """Sample one positive per query, with probability proportional to grade."""
    selected = np.empty(qrels.n_queries, dtype=np.int64)
    for query in range(qrels.n_queries):
        indices, scores = qrels.row(query)
        selected[query] = rng.choice(indices, p=scores / scores.sum())
    return selected


def contrastive_loss_and_grad(
    queries: np.ndarray,
    candidates: np.ndarray,
    base_log_weights: np.ndarray,
    delta: np.ndarray,
    temperature: float,
    regularization: float,
) -> tuple[float, np.ndarray]:
    """Loss and analytic delta gradient; candidates[:, 0] are positives.

    Inputs are already projected into the frozen PCA basis. The derivative of
    cosine normalization is included for both queries and candidate documents.
    """
    if temperature <= 0 or regularization < 0:
        raise ValueError("Invalid temperature or regularization")
    correction = delta - delta.mean()
    log_weights = base_log_weights + correction
    weights = np.exp(log_weights - log_weights.max())
    q = unit_vectors(queries * weights)
    c = unit_vectors(candidates * weights)
    logits = np.einsum("bk,bck->bc", q, c) / temperature
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    data_loss = np.mean(np.log(exp_logits.sum(axis=1)) - shifted[:, 0])
    loss = data_loss + regularization * np.mean(correction**2)

    score_grad = probabilities.copy()
    score_grad[:, 0] -= 1
    score_grad /= len(q) * temperature
    q_grad = np.einsum("bc,bck->bk", score_grad, c)
    c_grad = score_grad[:, :, None] * q[:, None, :]
    q_log_grad = q * (q_grad - q * np.sum(q_grad * q, axis=-1, keepdims=True))
    c_log_grad = c * (c_grad - c * np.sum(c_grad * c, axis=-1, keepdims=True))
    grad = q_log_grad.sum(axis=0) + c_log_grad.sum(axis=(0, 1))
    grad += 2 * regularization * correction / len(correction)
    grad -= grad.mean()
    return float(loss), grad


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    negatives: int = 32
    learning_rate: float = 0.03
    temperature: float = 0.1
    regularization: float = 0.01
    max_log_correction: float = 4.0
    eval_every: int = 5
    seed: int = 42

    def validate(self) -> None:
        for name in ("epochs", "batch_size", "negatives", "eval_every"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "temperature", "max_log_correction"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.regularization) or self.regularization < 0:
            raise ValueError("regularization must be finite and nonnegative")
        if self.max_log_correction > 50:
            raise ValueError("max_log_correction must be <=50 for numerical stability")


class SpectralAdapter:
    """Frozen PCA plus learned positive component scales; no text encoder."""

    VERSION = 1

    def __init__(self, n_components: int, gamma: float = 0.5, eigenvalue_floor: float = 1e-6):
        if not isinstance(n_components, int) or n_components < 1:
            raise ValueError("n_components must be a positive integer")
        if not np.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        if not np.isfinite(eigenvalue_floor) or not 0 < eigenvalue_floor < 1:
            raise ValueError("eigenvalue_floor must be between 0 and 1")
        self.n_components = n_components
        self.gamma = gamma
        self.eigenvalue_floor = eigenvalue_floor
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.delta_: np.ndarray | None = None
        self.history_: list[dict] = []
        self.training_config_: dict | None = None
        self.best_epoch_: int | None = None

    def _require_pca(self) -> None:
        if self.mean_ is None:
            raise RuntimeError("Call fit_pca before transforming or training")

    def fit_pca(self, training_documents: np.ndarray) -> SpectralAdapter:
        docs = matrix(training_documents, "training_documents")
        if len(docs) < 2:
            raise ValueError("PCA requires at least two documents")
        mean = docs.mean(axis=0)
        _, singular_values, vt = np.linalg.svd(docs - mean, full_matrices=False)
        tolerance = max(docs.shape) * np.finfo(np.float64).eps * singular_values[0]
        rank = int(np.sum(singular_values > tolerance))
        if self.n_components > rank:
            raise ValueError(f"Requested {self.n_components} components, but PCA rank is {rank}")
        self.mean_ = mean
        self.components_ = vt[: self.n_components].T.copy()
        self.eigenvalues_ = singular_values[: self.n_components] ** 2 / (len(docs) - 1)
        self.delta_ = np.zeros(self.n_components)
        self.history_ = []
        self.training_config_ = None
        self.best_epoch_ = None
        return self

    def project(self, embeddings: np.ndarray) -> np.ndarray:
        self._require_pca()
        x = matrix(embeddings, "embeddings")
        if x.shape[1] != len(self.mean_):
            raise ValueError(f"Expected {len(self.mean_)} input dimensions, got {x.shape[1]}")
        return (x - self.mean_) @ self.components_

    def base_log_weights(self, gamma: float | None = None) -> np.ndarray:
        self._require_pca()
        gamma = self.gamma if gamma is None else gamma
        if not np.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        relative = self.eigenvalues_ / self.eigenvalues_[0]
        log_weights = -0.5 * gamma * np.log(np.maximum(relative, self.eigenvalue_floor))
        return log_weights - log_weights.mean()

    def transform(
        self, embeddings: np.ndarray, *, learned: bool = True, gamma: float | None = None
    ) -> np.ndarray:
        if learned and gamma is not None:
            raise ValueError("Set learned=False to override the baseline gamma")
        projected = self.project(embeddings)
        log_weights = self.base_log_weights(gamma)
        if learned:
            log_weights += self.delta_ - self.delta_.mean()
        return unit_vectors(projected * np.exp(log_weights - log_weights.max()))

    def fit(
        self,
        queries: np.ndarray,
        documents: np.ndarray,
        relevant: np.ndarray | Qrels,
        config: TrainConfig | None = None,
        validation: tuple[np.ndarray, np.ndarray, np.ndarray | Qrels] | None = None,
        callback: Callable[[dict], None] | None = None,
    ) -> SpectralAdapter:
        """Train from zero corrections; PCA must already be fit on training data.

        Validation selects the best nDCG@10 checkpoint, including epoch zero.
        Without validation, the last epoch is retained. Test data never enter fit.
        """
        self._require_pca()
        config = config or TrainConfig()
        config.validate()
        q = self.project(queries)
        d = self.project(documents)
        judgments = as_qrels(relevant, len(q), len(d))
        if len(d) < 2:
            raise ValueError("Training requires at least two candidate documents")
        unit_vectors(q)
        unit_vectors(d)
        validation_projected = None
        if validation is not None:
            vq, vd, vi = validation
            vq, vd = self.project(vq), self.project(vd)
            vi = as_qrels(vi, len(vq), len(vd))
            unit_vectors(vq)
            unit_vectors(vd)
            validation_projected = (vq, vd, vi)

        self.delta_ = np.zeros(self.n_components)
        self.history_ = []
        self.training_config_ = asdict(config)
        self.best_epoch_ = 0 if validation is not None else config.epochs
        base = self.base_log_weights()
        rng = np.random.default_rng(config.seed)
        momentum = np.zeros_like(self.delta_)
        variance = np.zeros_like(self.delta_)
        best_delta = self.delta_.copy()
        best_score = -np.inf
        step = 0

        def validate() -> dict[str, float] | None:
            if validation_projected is None:
                return None
            vq, vd, vi = validation_projected
            log_weights = base + self.delta_
            weights = np.exp(log_weights - log_weights.max())
            return retrieval_metrics(vq * weights, vd * weights, vi)

        initial = validate()
        if initial is not None:
            best_score = initial["nDCG@10"]
        initial_row = {"epoch": 0, "train_loss": None, "validation": initial}
        self.history_.append(initial_row)
        if callback:
            callback(initial_row)

        for epoch in range(1, config.epochs + 1):
            ids = sample_positive_documents(rng, judgments)
            order = rng.permutation(len(q))
            total_loss = 0.0
            for start in range(0, len(q), config.batch_size):
                batch = order[start : start + config.batch_size]
                negatives = sample_negatives_excluding_qrels(
                    rng, judgments, batch, config.negatives
                )
                candidates = np.concatenate((ids[batch, None], negatives), axis=1)
                loss, grad = contrastive_loss_and_grad(
                    q[batch], d[candidates], base, self.delta_,
                    config.temperature, config.regularization,
                )
                if not np.isfinite(loss) or not np.isfinite(grad).all():
                    raise FloatingPointError("Training produced a non-finite loss or gradient")
                total_loss += loss * len(batch)
                step += 1
                momentum = 0.9 * momentum + 0.1 * grad
                variance = 0.999 * variance + 0.001 * grad**2
                corrected_m = momentum / (1 - 0.9**step)
                corrected_v = variance / (1 - 0.999**step)
                self.delta_ -= config.learning_rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
                # A common log-scale cancels after normalization; fix that gauge.
                self.delta_ -= self.delta_.mean()
                magnitude = float(np.max(np.abs(self.delta_)))
                if magnitude > config.max_log_correction:
                    self.delta_ *= config.max_log_correction / magnitude

            metrics = validate() if epoch % config.eval_every == 0 or epoch == config.epochs else None
            if metrics is not None and metrics["nDCG@10"] > best_score + 1e-12:
                best_score = metrics["nDCG@10"]
                best_delta = self.delta_.copy()
                self.best_epoch_ = epoch
            row = {"epoch": epoch, "train_loss": total_loss / len(q), "validation": metrics}
            self.history_.append(row)
            if callback:
                callback(row)
        if validation is not None:
            self.delta_ = best_delta
        return self

    def save(self, path: str | Path) -> None:
        self._require_pca()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": self.VERSION, "n_components": self.n_components,
            "gamma": self.gamma, "eigenvalue_floor": self.eigenvalue_floor,
            "training_config": self.training_config_, "best_epoch": self.best_epoch_,
            "history": self.history_,
        }
        with path.open("wb") as handle:
            np.savez_compressed(
                handle, mean=self.mean_, components=self.components_,
                eigenvalues=self.eigenvalues_, delta=self.delta_,
                metadata=np.array(json.dumps(metadata, allow_nan=False)),
            )

    @classmethod
    def load(cls, path: str | Path) -> SpectralAdapter:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
            if meta.get("version") != cls.VERSION:
                raise ValueError("Unsupported model version")
            model = cls(meta["n_components"], meta["gamma"], meta["eigenvalue_floor"])
            model.mean_ = np.array(data["mean"], dtype=np.float64)
            model.components_ = np.array(data["components"], dtype=np.float64)
            model.eigenvalues_ = np.array(data["eigenvalues"], dtype=np.float64)
            model.delta_ = np.array(data["delta"], dtype=np.float64)
        k = model.n_components
        if model.mean_.ndim != 1 or len(model.mean_) == 0:
            raise ValueError("Invalid stored mean")
        if model.components_.shape != (len(model.mean_), k):
            raise ValueError("Invalid stored PCA shape")
        if model.eigenvalues_.shape != (k,) or model.delta_.shape != (k,):
            raise ValueError("Invalid stored parameter shape")
        for array in (model.mean_, model.components_, model.eigenvalues_, model.delta_):
            if not np.isfinite(array).all():
                raise ValueError("Non-finite stored parameters")
        if np.any(model.eigenvalues_ <= 0):
            raise ValueError("Stored eigenvalues must be positive")
        if not np.allclose(model.components_.T @ model.components_, np.eye(k), atol=1e-7):
            raise ValueError("Stored PCA basis is not orthonormal")
        if np.any(np.diff(model.eigenvalues_) > 0) or np.max(np.abs(model.delta_)) > 50:
            raise ValueError("Invalid eigenvalue ordering or extreme stored weights")
        model.history_ = meta["history"]
        model.training_config_ = meta["training_config"]
        model.best_epoch_ = meta["best_epoch"]
        return model
