import sys
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.retrieval.corpus import load_corpus
from src.retrieval.semantic_retriever import SemanticRetriever


EVALUATION_DIR = ROOT / "evaluation"

TOP_K_VALUES = [5, 10, 20]

REPEATS = 5

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64


def load_ground_truth():

    with (
        EVALUATION_DIR / "ground_truth.jsonl"
    ).open(encoding="utf-8-sig") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def build_indexes(embeddings):

    dimension = embeddings.shape[1]

    # Exact inner-product index.

    start = perf_counter()

    flat = faiss.IndexFlatIP(dimension)

    flat.add(embeddings)

    flat_build_ms = (
        perf_counter() - start
    ) * 1000

    # Approximate HNSW index.

    start = perf_counter()

    hnsw = faiss.IndexHNSWFlat(
        dimension,
        HNSW_M,
        faiss.METRIC_INNER_PRODUCT
    )

    hnsw.hnsw.efConstruction = (
        HNSW_EF_CONSTRUCTION
    )

    hnsw.hnsw.efSearch = HNSW_EF_SEARCH

    hnsw.add(embeddings)

    hnsw_build_ms = (
        perf_counter() - start
    ) * 1000

    index_statistics = [
        {
            "method": "Sklearn cosine",
            "build_time_ms": 0,
            "storage_mb": (
                embeddings.nbytes / 1_000_000
            )
        },
        {
            "method": "NumPy dot product",
            "build_time_ms": 0,
            "storage_mb": (
                embeddings.nbytes / 1_000_000
            )
        },
        {
            "method": "FAISS FlatIP",
            "build_time_ms": flat_build_ms,
            "storage_mb": (
                faiss.serialize_index(flat).nbytes
                / 1_000_000
            )
        },
        {
            "method": "FAISS HNSW",
            "build_time_ms": hnsw_build_ms,
            "storage_mb": (
                faiss.serialize_index(hnsw).nbytes
                / 1_000_000
            )
        }
    ]

    return flat, hnsw, index_statistics


def sklearn_search(query, embeddings, top_k):

    scores = cosine_similarity(
        query,
        embeddings
    )[0]

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:top_k]

    return indices


def numpy_search(query, embeddings, top_k):

    scores = (
        embeddings @ query[0]
    )

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:top_k]

    return indices


def faiss_search(query, index, top_k):

    scores, indices = index.search(
        query,
        top_k
    )

    return indices[0]


def timed_search(search_function):

    timings = []

    indices = None

    for _ in range(REPEATS):

        start = perf_counter()

        indices = search_function()

        timings.append(
            (perf_counter() - start) * 1000
        )

    return indices, float(np.median(timings))


def evaluate_retrieval(
    truth,
    indices,
    chunks,
    reference_indices,
    method,
    top_k,
    latency
):

    retrieved_chunks = {
        chunks[int(index)]["chunk_id"]
        for index in indices
        if index >= 0
    }

    retrieved_documents = {
        chunks[int(index)]["document_id"]
        for index in indices
        if index >= 0
    }

    exact_indices = set(
        reference_indices.tolist()
    )

    returned_indices = set(
        indices.tolist()
    )

    agreement = (
        len(exact_indices & returned_indices)
        / len(exact_indices)
    )

    record = {
        "query_id": truth["query_id"],
        "category": truth["category"],
        "answerable": truth["answerable"],
        "method": method,
        "top_k": top_k,
        "search_latency_ms": latency,
        "exact_search_agreement": agreement
    }

    if truth["answerable"]:

        relevant_chunks = set(
            truth["relevant_chunk_ids"]
        )

        relevant_documents = set(
            truth["relevant_document_ids"]
        )

        record.update({
            "passage_recall": (
                len(
                    retrieved_chunks
                    & relevant_chunks
                )
                / len(relevant_chunks)
            ),
            "document_recall": (
                len(
                    retrieved_documents
                    & relevant_documents
                )
                / len(relevant_documents)
            ),
            "passage_hit": int(
                bool(
                    retrieved_chunks
                    & relevant_chunks
                )
            ),
            "document_hit": int(
                bool(
                    retrieved_documents
                    & relevant_documents
                )
            )
        })

    return record


def main():

    print("Loading corpus and semantic model...")

    chunks = load_corpus()

    retriever = SemanticRetriever(chunks)

    truth = load_ground_truth()

    assert len(truth) == 50

    embeddings = np.ascontiguousarray(
        retriever.embeddings,
        dtype=np.float32
    )

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-4
    ), "Embeddings are not normalised."

    print("Passages:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Encoding device:", retriever.device)

    # Control CPU parallelism for fair comparison.

    faiss.omp_set_num_threads(1)

    with threadpool_limits(limits=1):

        print("\nBuilding vector indexes...")

        flat, hnsw, index_statistics = (
            build_indexes(embeddings)
        )

        assert flat.ntotal == len(chunks)
        assert hnsw.ntotal == len(chunks)

        print("\nEncoding evaluation queries...")

        start = perf_counter()

        query_embeddings = retriever.model.encode(
            [item["query"] for item in truth],
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        encoding_seconds = (
            perf_counter() - start
        )

        query_embeddings = np.ascontiguousarray(
            query_embeddings,
            dtype=np.float32
        )

        assert np.isfinite(query_embeddings).all()

        # Warm up all search methods.

        warmup = query_embeddings[:1]

        sklearn_search(warmup, embeddings, 5)
        numpy_search(warmup, embeddings, 5)
        faiss_search(warmup, flat, 5)
        faiss_search(warmup, hnsw, 5)

        records = []

        for i, item in enumerate(truth):

            query = query_embeddings[i:i + 1]

            for top_k in TOP_K_VALUES:

                methods = {
                    "Sklearn cosine": lambda: (
                        sklearn_search(
                            query,
                            embeddings,
                            top_k
                        )
                    ),
                    "NumPy dot product": lambda: (
                        numpy_search(
                            query,
                            embeddings,
                            top_k
                        )
                    ),
                    "FAISS FlatIP": lambda: (
                        faiss_search(
                            query,
                            flat,
                            top_k
                        )
                    ),
                    "FAISS HNSW": lambda: (
                        faiss_search(
                            query,
                            hnsw,
                            top_k
                        )
                    )
                }

                reference_indices = sklearn_search(
                    query,
                    embeddings,
                    top_k
                )

                # Rotate execution order to reduce
                # systematic ordering effects.

                names = list(methods)

                offset = (
                    i + top_k
                ) % len(names)

                names = (
                    names[offset:]
                    + names[:offset]
                )

                for method in names:

                    indices, latency = timed_search(
                        methods[method]
                    )

                    assert len(indices) == top_k
                    assert np.all(indices >= 0)
                    assert np.all(indices < len(chunks))

                    records.append(
                        evaluate_retrieval(
                            item,
                            indices,
                            chunks,
                            reference_indices,
                            method,
                            top_k,
                            latency
                        )
                    )

            print(
                f"[{i + 1:02d}/{len(truth)}] "
                f"{item['query_id']} completed"
            )

    df = pd.DataFrame(records)

    assert len(df) == 600

    df.to_csv(
        EVALUATION_DIR / "vector_search_results.csv",
        index=False
    )

    summary = []

    for (method, top_k), group in df.groupby(
        ["method", "top_k"]
    ):

        positive = group[
            group["answerable"] == True
        ]

        summary.append({
            "method": method,
            "top_k": top_k,
            "mean_search_latency_ms": (
                group["search_latency_ms"].mean()
            ),
            "median_search_latency_ms": (
                group["search_latency_ms"].median()
            ),
            "p95_search_latency_ms": (
                group["search_latency_ms"].quantile(0.95)
            ),
            "exact_search_agreement": (
                group["exact_search_agreement"].mean()
            ),
            "passage_recall": (
                positive["passage_recall"].mean()
            ),
            "document_recall": (
                positive["document_recall"].mean()
            ),
            "passage_hit_rate": (
                positive["passage_hit"].mean()
            ),
            "document_hit_rate": (
                positive["document_hit"].mean()
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        EVALUATION_DIR / "vector_search_summary.csv",
        index=False
    )

    index_df = pd.DataFrame(index_statistics)

    index_df.to_csv(
        EVALUATION_DIR / "vector_index_statistics.csv",
        index=False
    )

    metadata = {
        "corpus_size": len(chunks),
        "embedding_dimension": embeddings.shape[1],
        "evaluation_queries": len(truth),
        "top_k_values": TOP_K_VALUES,
        "repeats": REPEATS,
        "cpu_threads": 1,
        "encoding_device": retriever.device,
        "query_encoding_seconds": encoding_seconds,
        "faiss_version": faiss.__version__,
        "hnsw_m": HNSW_M,
        "hnsw_ef_construction": HNSW_EF_CONSTRUCTION,
        "hnsw_ef_search": HNSW_EF_SEARCH
    }

    with (
        EVALUATION_DIR / "vector_search_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n========== VECTOR SEARCH RESULTS ==========\n")

    print(
        summary_df.round(6).to_string(index=False)
    )

    print("\n========== INDEX STATISTICS ==========\n")

    print(
        index_df.round(6).to_string(index=False)
    )

    print(
        "\nQuery encoding seconds:",
        round(encoding_seconds, 4)
    )

    print("Total experiments:", len(df))

    print("\nAll vector search assertions passed.")
    print("Evaluation files saved successfully.")


if __name__ == "__main__":
    main()