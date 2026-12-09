import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from beir_data import load_beir_dataset


def write_tiny_beir(root: Path) -> None:
    (root / "qrels").mkdir(parents=True)
    with (root / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(12):
            handle.write(json.dumps({"_id": f"d{index}", "title": f"T{index}", "text": f"body {index}"}) + "\n")
    with (root / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(6):
            handle.write(json.dumps({"_id": f"q{index}", "text": f"question {index}"}) + "\n")
    rows = {
        "train": [("q0", "d0", 2), ("q0", "d1", 1), ("q1", "d2", 1)],
        "dev": [("q2", "d3", 2), ("q3", "d4", 1)],
        "test": [("q4", "d5", 2), ("q4", "d6", 1), ("q5", "d7", 1)],
    }
    for split, values in rows.items():
        with (root / "qrels" / f"{split}.tsv").open("w", encoding="utf-8") as handle:
            handle.write("query-id\tcorpus-id\tscore\n")
            for row in values:
                handle.write("\t".join(map(str, row)) + "\n")


class BeirPipelineTests(unittest.TestCase):
    def test_loader_preserves_splits_and_graded_qrels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "nfcorpus"
            write_tiny_beir(root)
            dataset = load_beir_dataset("nfcorpus", root)
            document_ids, query_ids = dataset.selected_ids()
            kept, qrels = dataset.qrels_for_ids("train", query_ids, document_ids)
            self.assertEqual(kept, ["q0", "q1"])
            np.testing.assert_array_equal(qrels.scores, [2, 1, 1])
            self.assertEqual(qrels.n_documents, 12)

    def test_small_experiment_writes_reproducibility_artifacts(self):
        script = Path(__file__).resolve().parents[1] / "run_beir_experiment.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_path = root / "nfcorpus"
            write_tiny_beir(dataset_path)
            dataset = load_beir_dataset("nfcorpus", dataset_path)
            rng = np.random.default_rng(4)
            documents = rng.normal(size=(12, 8)).astype(np.float32)
            queries = documents[[0, 2, 3, 4, 5, 7]] + rng.normal(scale=0.02, size=(6, 8))
            cache = root / "cache.npz"
            with cache.open("wb") as handle:
                np.savez_compressed(
                    handle, documents=documents, queries=queries.astype(np.float32),
                    document_ids=np.array([f"d{i}" for i in range(12)]),
                    query_ids=np.array([f"q{i}" for i in range(6)]),
                    metadata=np.array(json.dumps({
                        "dataset": "nfcorpus", "dataset_source_sha256": dataset.source_sha256,
                    })),
                )
            output = root / "result"
            command = [
                sys.executable, str(script), "--dataset-dir", str(dataset_path),
                "--embeddings", str(cache), "--output", str(output),
                "--dimensions", "4", "--gamma-grid", "0.5",
                "--regularization-grid", "0.01", "--epochs", "1",
                "--eval-every", "1", "--negatives", "2", "--batch-size", "2",
            ]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "report.json").read_text())
            self.assertIn("learned_spectral", report["results"]["4"]["test_metrics"])
            self.assertTrue((output / "k4" / "model.npz").is_file())
            self.assertTrue((output / "k4" / "weights.csv").is_file())


if __name__ == "__main__":
    unittest.main()

