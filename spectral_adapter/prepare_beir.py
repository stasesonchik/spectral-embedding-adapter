"""Download BEIR data and cache frozen E5 embeddings with exact metadata."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from beir_data import download_beir_dataset, load_beir_dataset


MODEL_ID = "intfloat/e5-small-v2"
MODEL_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"


def _texts(dataset, document_ids: list[str], query_ids: list[str]) -> tuple[list[str], list[str]]:
    documents = []
    for document_id in document_ids:
        row = dataset.corpus[document_id]
        body = f"{row['title']}\n{row['text']}" if row["title"] else row["text"]
        documents.append(f"passage: {body}")
    queries = [f"query: {dataset.queries[query_id]}" for query_id in query_ids]
    return documents, queries


def _device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_texts(texts, tokenizer, model, torch, device: str, batch_size: int, max_length: int):
    vectors = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size], max_length=max_length,
                padding=True, truncation=True, return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            embeddings = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            vectors.append(embeddings.cpu().numpy().astype(np.float32))
            print(f"encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return np.concatenate(vectors), time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("nfcorpus", "fiqa"), default="nfcorpus")
    parser.add_argument("--data-root", default="data/beir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--max-documents", type=int, help="Smoke-test subset; not for reporting quality")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 1:
        parser.error("batch-size and max-length must be positive")
    output = Path(args.output)
    started = time.perf_counter()
    dataset_path = download_beir_dataset(args.dataset, args.data_root)
    dataset = load_beir_dataset(args.dataset, dataset_path)
    document_ids, query_ids = dataset.selected_ids(args.max_documents)
    documents, queries = _texts(dataset, document_ids, query_ids)
    if output.exists():
        try:
            with np.load(output, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                compatible = (
                    metadata.get("dataset") == args.dataset
                    and metadata.get("dataset_source_sha256") == dataset.source_sha256
                    and metadata.get("model", {}).get("id") == MODEL_ID
                    and metadata.get("model", {}).get("revision") == MODEL_REVISION
                    and metadata.get("preprocessing", {}).get("max_length") == args.max_length
                    and metadata.get("subset", {}).get("max_documents") == args.max_documents
                    and metadata.get("counts") == {
                        "documents": len(document_ids), "queries": len(query_ids)
                    }
                )
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
            parser.error(f"Existing cache is unreadable and will not be overwritten: {error}")
        if not compatible:
            parser.error(f"Existing cache metadata is incompatible; use a new path: {output}")
        print(f"Reusing compatible cache: {output.resolve()}")
        return

    try:
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        parser.error(f"Install requirements-real.txt before encoding: {error}")
    device = _device(torch, args.device)
    print(f"Loading {MODEL_ID}@{MODEL_REVISION} on {device}", flush=True)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device).eval()
    model_load_seconds = time.perf_counter() - load_started
    document_embeddings, document_seconds = encode_texts(
        documents, tokenizer, model, torch, device, args.batch_size, args.max_length
    )
    query_embeddings, query_seconds = encode_texts(
        queries, tokenizer, model, torch, device, args.batch_size, args.max_length
    )
    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": args.dataset,
        "dataset_source_sha256": dataset.source_sha256,
        "subset": {
            "max_documents": args.max_documents,
            "selection": "full corpus" if args.max_documents is None else "qrels-frequency smoke subset; test labels touched; never report as quality",
        },
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "preprocessing": {
            "query_prefix": "query: ", "document_prefix": "passage: ",
            "document_fields": "title + newline + text (newline omitted for empty title)",
            "pooling": "attention-mask-weighted mean of last hidden state",
            "normalization": "L2", "max_length": args.max_length, "truncation": True,
        },
        "counts": {"documents": len(document_ids), "queries": len(query_ids)},
        "embedding_dimension": int(document_embeddings.shape[1]),
        "storage_dtype": "float32",
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "transformers": transformers.__version__, "device": device,
        },
        "timing_seconds": {
            "model_load": model_load_seconds, "documents": document_seconds,
            "queries": query_seconds, "total": time.perf_counter() - started,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, documents=document_embeddings, queries=query_embeddings,
            document_ids=np.asarray(document_ids), query_ids=np.asarray(query_ids),
            metadata=np.array(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
        )
    temporary.replace(output)
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
