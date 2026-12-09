"""Small dependency-free loader for official BEIR archives and graded qrels."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np

from spectral_adapter import Qrels


DATASETS = {
    "nfcorpus": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "md5": "a89dba18a62ef92f7d323ec890a0d38d",
    },
    "fiqa": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
        "md5": "17918ed23cd04fb15047f73e6c3bd9d9",
    },
}
SPLITS = ("train", "dev", "test")


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_files(path: Path) -> list[Path]:
    return [path / "corpus.jsonl", path / "queries.jsonl"] + [
        path / "qrels" / f"{split}.tsv" for split in SPLITS
    ]


def download_beir_dataset(name: str, data_root: str | Path) -> Path:
    """Download an official BEIR archive, verify MD5, and extract safely."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    data_root = Path(data_root)
    destination = data_root / name
    required = _required_files(destination)
    if all(path.is_file() for path in required):
        return destination
    if destination.exists():
        raise ValueError(f"Incomplete dataset directory already exists: {destination}")
    data_root.mkdir(parents=True, exist_ok=True)
    archive = data_root / f"{name}.zip"
    if not archive.exists():
        partial = data_root / f".{name}.zip.part"
        print(f"Downloading {DATASETS[name]['url']}", flush=True)
        with urllib.request.urlopen(DATASETS[name]["url"]) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(archive)
    actual_md5 = file_hash(archive, "md5")
    if actual_md5 != DATASETS[name]["md5"]:
        raise ValueError(f"MD5 mismatch for {archive}: {actual_md5}")
    with zipfile.ZipFile(archive) as zipped:
        root = data_root.resolve()
        for member in zipped.infolist():
            target = (data_root / member.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
        zipped.extractall(data_root)
    if not all(path.is_file() for path in required):
        raise ValueError(f"Archive did not contain the expected BEIR layout: {archive}")
    return destination


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    return rows


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or len(header) < 3:
            raise ValueError(f"Invalid qrels header: {path}")
        for row in reader:
            if len(row) < 3:
                raise ValueError(f"Invalid qrels row in {path}: {row}")
            query_id, document_id, score = row[0], row[1], int(row[2])
            if score > 0:
                result.setdefault(query_id, {})[document_id] = score
    return result


@dataclass(frozen=True)
class BeirDataset:
    name: str
    path: Path
    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, dict[str, int]]]
    source_sha256: dict[str, str]

    def selected_ids(self, max_documents: int | None = None) -> tuple[list[str], list[str]]:
        document_ids = list(self.corpus)
        if max_documents is not None:
            if max_documents < 2:
                raise ValueError("max_documents must be at least two")
            # Smoke-test only: maximize the number of usable labeled queries.
            counts = Counter(
                document_id
                for split in SPLITS
                for row in self.qrels[split].values()
                for document_id in row
            )
            order = {document_id: index for index, document_id in enumerate(document_ids)}
            document_ids = sorted(document_ids, key=lambda item: (-counts[item], order[item]))[
                :max_documents
            ]
        selected = set(document_ids)
        query_ids = []
        seen = set()
        for split in SPLITS:
            for query_id, row in self.qrels[split].items():
                if query_id not in seen and any(document_id in selected for document_id in row):
                    query_ids.append(query_id)
                    seen.add(query_id)
        return document_ids, query_ids

    def qrels_for_ids(
        self, split: str, query_ids: list[str], document_ids: list[str]
    ) -> tuple[list[str], Qrels]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        document_index = {value: index for index, value in enumerate(document_ids)}
        available_queries = set(query_ids)
        rows = []
        kept_query_ids = []
        for query_id, judgments in self.qrels[split].items():
            if query_id not in available_queries:
                continue
            row = {
                document_index[document_id]: score
                for document_id, score in judgments.items()
                if document_id in document_index and score > 0
            }
            if row:
                kept_query_ids.append(query_id)
                rows.append(row)
        return kept_query_ids, Qrels.from_mappings(rows, len(document_ids))


def load_beir_dataset(name: str, path: str | Path) -> BeirDataset:
    path = Path(path)
    missing = [str(item) for item in _required_files(path) if not item.is_file()]
    if missing:
        raise ValueError(f"Missing BEIR files: {missing}")
    corpus_rows = _read_jsonl(path / "corpus.jsonl")
    query_rows = _read_jsonl(path / "queries.jsonl")
    corpus = {}
    for row in corpus_rows:
        document_id = str(row["_id"])
        if document_id in corpus:
            raise ValueError(f"Duplicate document id: {document_id}")
        corpus[document_id] = {"title": row.get("title") or "", "text": row.get("text") or ""}
    queries = {str(row["_id"]): str(row["text"]) for row in query_rows}
    if len(queries) != len(query_rows):
        raise ValueError("Duplicate query id")
    qrels = {split: _read_qrels(path / "qrels" / f"{split}.tsv") for split in SPLITS}
    for split, split_qrels in qrels.items():
        unknown_queries = set(split_qrels) - set(queries)
        unknown_documents = {
            document_id for row in split_qrels.values() for document_id in row
        } - set(corpus)
        if unknown_queries or unknown_documents:
            raise ValueError(
                f"{split} qrels reference unknown ids: "
                f"queries={len(unknown_queries)}, documents={len(unknown_documents)}"
            )
    files = _required_files(path)
    hashes = {str(file.relative_to(path)): file_hash(file) for file in files}
    return BeirDataset(name, path, corpus, queries, qrels, hashes)

