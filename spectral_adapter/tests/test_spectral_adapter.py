import tempfile
from pathlib import Path
import unittest
import json
import subprocess
import sys

import numpy as np

from run_experiment import synthetic_dataset, validate_dataset
from spectral_adapter import (
    Qrels, SpectralAdapter, TrainConfig, contrastive_loss_and_grad,
    retrieval_metrics, sample_negatives, sample_negatives_excluding_qrels,
    sample_positive_documents, unit_vectors,
)


class SpectralAdapterTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.docs = self.rng.normal(size=(80, 8))

    def test_analytic_gradient_matches_finite_differences(self):
        q = self.rng.normal(size=(4, 5))
        c = self.rng.normal(size=(4, 6, 5))
        base = self.rng.normal(scale=0.3, size=5)
        delta = self.rng.normal(scale=0.2, size=5)
        _, gradient = contrastive_loss_and_grad(q, c, base, delta, 0.2, 0.07)
        numeric = np.zeros(5)
        for i in range(5):
            step = np.eye(5)[i] * 1e-6
            plus = contrastive_loss_and_grad(q, c, base, delta + step, 0.2, 0.07)[0]
            minus = contrastive_loss_and_grad(q, c, base, delta - step, 0.2, 0.07)[0]
            numeric[i] = (plus - minus) / 2e-6
        np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)

    def test_pca_and_whitening_limits(self):
        model = SpectralAdapter(5).fit_pca(self.docs)
        projected = model.project(self.docs)
        np.testing.assert_allclose(
            model.transform(self.docs, learned=False, gamma=0), unit_vectors(projected), atol=1e-12,
        )
        weighted = projected * np.exp(model.base_log_weights(gamma=1))
        covariance = np.cov(weighted, rowvar=False)
        np.testing.assert_allclose(covariance, np.eye(5) * covariance[0, 0], atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(model.transform(self.docs), axis=1), 1.0)

    def test_global_scale_is_unidentifiable(self):
        model = SpectralAdapter(5).fit_pca(self.docs)
        initial = model.transform(self.docs)
        model.delta_ += 10
        np.testing.assert_allclose(initial, model.transform(self.docs), atol=1e-12)

    def test_metrics_known_ranks_and_ties(self):
        docs = np.array([[1., 0.], [1., 0.], [0., 1.]])
        queries = np.array([[1., 0.], [1., 0.]])
        scores = retrieval_metrics(queries, docs, np.array([0, 1]), ks=(1, 2))
        self.assertEqual(scores["Recall@1"], 0.5)
        self.assertEqual(scores["Recall@2"], 1.0)
        self.assertEqual(scores["MRR@2"], 0.75)
        self.assertAlmostEqual(scores["nDCG@2"], (1 + 1 / np.log2(3)) / 2)
        self.assertEqual(scores, retrieval_metrics(queries, docs, np.array([0, 1]), ks=(1, 2), batch_size=1))

    def test_negative_sampling_excludes_positive(self):
        ids = np.arange(8)
        negatives = sample_negatives(self.rng, ids, 8, 100)
        self.assertFalse(np.any(negatives == ids[:, None]))
        self.assertTrue(np.all((negatives >= 0) & (negatives < 8)))

    def test_graded_multi_positive_metrics(self):
        docs = np.eye(4)
        queries = np.array([[1.0, 0.9, 0.0, 0.0], [0.0, 0.0, 1.0, 0.9]])
        qrels = Qrels.from_mappings([{0: 1, 1: 2}, {2: 3}], n_documents=4)
        metrics = retrieval_metrics(queries, docs, qrels, ks=(1, 2))
        self.assertAlmostEqual(metrics["Recall@1"], 0.75)
        self.assertEqual(metrics["Recall@2"], 1.0)
        expected_first = ((2**1 - 1) / (2**2 - 1) + 1.0) / 2
        self.assertAlmostEqual(metrics["nDCG@1"], expected_first)
        first_query_dcg = 1 + 3 / np.log2(3)
        first_query_idcg = 3 + 1 / np.log2(3)
        self.assertAlmostEqual(metrics["nDCG@2"], (first_query_dcg / first_query_idcg + 1) / 2)

    def test_multi_positive_sampling_uses_grades_and_excludes_all_positives(self):
        qrels = Qrels.from_mappings([{0: 1, 2: 4}, {1: 1}], n_documents=6)
        query_ids = np.repeat(np.arange(2), 100)
        negatives = sample_negatives_excluding_qrels(self.rng, qrels, query_ids, 8)
        self.assertFalse(np.isin(negatives[:100], [0, 2]).any())
        self.assertFalse(np.isin(negatives[100:], [1]).any())
        draws = np.array([sample_positive_documents(self.rng, qrels)[0] for _ in range(500)])
        self.assertGreater(np.sum(draws == 2), np.sum(draws == 0))

    def test_training_accepts_multi_positive_qrels(self):
        qrels = Qrels.from_mappings(
            [{index: 2, (index + 1) % len(self.docs): 1} for index in range(12)],
            n_documents=len(self.docs),
        )
        model = SpectralAdapter(5).fit_pca(self.docs)
        model.fit(
            self.docs[:12], self.docs, qrels,
            TrainConfig(epochs=2, batch_size=4, negatives=4),
        )
        self.assertTrue(np.isfinite(model.delta_).all())

    def test_rejects_invalid_inputs_and_rank(self):
        with self.assertRaises(RuntimeError):
            SpectralAdapter(3).transform(self.docs)
        with self.assertRaises(ValueError):
            SpectralAdapter(3).fit_pca(np.ones((8, 4)))
        with self.assertRaises(ValueError):
            SpectralAdapter(3).fit_pca(np.full((8, 4), np.nan))
        model = SpectralAdapter(3).fit_pca(self.docs)
        with self.assertRaises(ValueError):
            model.transform(np.ones((2, 9)))
        with self.assertRaises(ValueError):
            model.transform(model.mean_[None, :])
        with self.assertRaises(ValueError):
            model.fit(self.docs[:2], self.docs, np.array([0., 1.]))
        with self.assertRaises(ValueError):
            model.fit(self.docs[:2], self.docs, np.array([0, 100]))
        with self.assertRaises(ValueError):
            TrainConfig(temperature=0).validate()
        with self.assertRaises(ValueError):
            model.transform(self.docs, gamma=1)

    def test_rank_deficient_data_usable_at_valid_k(self):
        docs = np.column_stack((self.docs[:, :2], self.docs[:, :2]))
        SpectralAdapter(2).fit_pca(docs)
        with self.assertRaises(ValueError):
            SpectralAdapter(3).fit_pca(docs)

    def test_training_improves_toy_problem_and_restores_validation_best(self):
        data = synthetic_dataset(17)
        validate_dataset(data)
        train = data["train_documents"]
        config = TrainConfig(epochs=20, eval_every=2, seed=5)
        model = SpectralAdapter(24).fit_pca(train)
        original_basis = model.components_.copy()
        original_mean = model.mean_.copy()
        validation = tuple(data[f"val_{key}"] for key in ("queries", "documents", "positive_ids"))
        model.fit(data["train_queries"], train, data["train_positive_ids"], config, validation)
        test_q, test_d, test_ids = (data[f"test_{key}"] for key in ("queries", "documents", "positive_ids"))
        baseline = retrieval_metrics(model.transform(test_q, learned=False), model.transform(test_d, learned=False), test_ids)
        learned = retrieval_metrics(model.transform(test_q), model.transform(test_d), test_ids)
        self.assertGreater(learned["nDCG@10"], baseline["nDCG@10"] + 0.15)
        self.assertLess(model.history_[-1]["train_loss"], model.history_[1]["train_loss"])
        np.testing.assert_array_equal(model.components_, original_basis)
        np.testing.assert_array_equal(model.mean_, original_mean)
        self.assertLessEqual(np.max(np.abs(model.delta_)), config.max_log_correction)
        self.assertAlmostEqual(float(model.delta_.mean()), 0, places=12)
        best = max(row["validation"]["nDCG@10"] for row in model.history_ if row["validation"])
        current = retrieval_metrics(model.transform(validation[0]), model.transform(validation[1]), validation[2])
        self.assertAlmostEqual(best, current["nDCG@10"])

    def test_training_is_reproducible_and_save_load_preserves_scores(self):
        queries = self.docs[:20] + self.rng.normal(scale=0.1, size=(20, 8))
        config = TrainConfig(epochs=3, negatives=4, batch_size=8)
        models = [SpectralAdapter(5).fit_pca(self.docs) for _ in range(2)]
        for model in models:
            model.fit(queries, self.docs, np.arange(20), config)
        np.testing.assert_array_equal(models[0].delta_, models[1].delta_)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.npz"
            models[0].save(path)
            restored = SpectralAdapter.load(path)
            np.testing.assert_array_equal(restored.transform(queries), models[0].transform(queries))
            self.assertEqual(restored.history_, models[0].history_)
            self.assertEqual(restored.training_config_, models[0].training_config_)

    def test_epoch_zero_is_retained_when_validation_cannot_improve(self):
        model = SpectralAdapter(5).fit_pca(self.docs)
        validation = (self.docs[:5], self.docs, np.arange(5))
        model.fit(
            self.docs[:20], self.docs, np.arange(20)[::-1],
            TrainConfig(epochs=3, negatives=4, eval_every=1), validation,
        )
        self.assertEqual(model.best_epoch_, 0)
        np.testing.assert_array_equal(model.delta_, np.zeros(5))

    def test_cli_train_transform_and_overwrite_protection(self):
        script = Path(__file__).resolve().parents[1] / "run_experiment.py"
        data = synthetic_dataset(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.npz"
            np.savez_compressed(dataset, **data)
            output = root / "run"
            train = [sys.executable, str(script), "train", "--data", str(dataset),
                     "--output", str(output), "--epochs", "3"]
            completed = subprocess.run(train, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report_bytes = (output / "report.json").read_bytes()
            report = json.loads(report_bytes)
            self.assertIn("learned_spectral", report["test_metrics"])
            rejected = subprocess.run(train, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual((output / "report.json").read_bytes(), report_bytes)
            inputs = root / "queries.npy"
            np.save(inputs, data["test_queries"])
            destination = root / "transformed.npy"
            command = [sys.executable, str(script), "transform", "--model", str(output / "model.npz"),
                       "--input", str(inputs), "--output", str(destination)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            expected = SpectralAdapter.load(output / "model.npz").transform(data["test_queries"]).astype(np.float32)
            np.testing.assert_array_equal(np.load(destination, allow_pickle=False), expected)
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)


if __name__ == "__main__":
    unittest.main()
