#!/usr/bin/env python
"""Generate deterministic support-shaped raw records for local load tests."""

import argparse
import json
from pathlib import Path

QUERIES = [
    "profile verification",
    "upload limits",
    "two factor authentication",
    "welcome bonus",
    "delivery fees",
    "password reset",
    "account security",
    "upload processing",
    "profile photo",
    "referral rewards",
    "api key",
    "shared workspace",
]


def counts(total: int) -> tuple[int, int, int]:
    if total < 3:
        raise SystemExit("--chunks must be at least 3 for the support-shaped corpus")
    articles = max(1, int(total * 0.70))
    offers = max(1, int(total * 0.10))
    videos = max(1, total - articles - offers)
    while articles + offers + videos > total:
        articles -= 1
    while articles + offers + videos < total:
        articles += 1
    return articles, offers, videos


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def article_record(index: int, kind: str) -> dict:
    topic = QUERIES[index % len(QUERIES)]
    portal_id = "800" if index % 2 == 0 else "801"
    folder_id = str(100 + index % 8)
    folder_name = ["Account", "Payments", "Security", "Delivery"][index % 4]
    return {
        "id": f"{kind}-{index:06d}",
        "title": f"{kind.title()} {topic} {index}",
        "content": (
            f"{topic} support article {index}. "
            f"portal {portal_id} folder {folder_name}. "
            "This short record is intentionally one chunk for load testing."
        ),
        "status": 2,
        "portal_id": portal_id,
        "folder_id": folder_id,
        "folder_name": folder_name,
        "updated_at": f"2026-06-{index % 28 + 1:02d}T00:00:00Z",
        "link": f"https://support.example.test/{kind}/{index:06d}",
    }


def video_record(index: int) -> dict:
    topic = QUERIES[index % len(QUERIES)]
    playlist_id = "playlist-support" if index % 2 == 0 else "playlist-product"
    video_id = f"video-{index:06d}"
    return {
        "video_id": video_id,
        "title": f"Video {topic} {index}",
        "description": f"{topic} walkthrough for support load testing.",
        "content": (
            f"{topic} video transcript {index}. "
            "This deterministic transcript is intentionally short."
        ),
        "video_url": f"https://youtube.example.test/watch?v={video_id}",
        "thumbnail_url": f"https://youtube.example.test/thumb/{video_id}.jpg",
        "playlist_id": playlist_id,
        "published_at": f"2026-05-{index % 28 + 1:02d}T00:00:00Z",
        "updated_at": f"2026-06-{index % 28 + 1:02d}T00:00:00Z",
    }


def embedding_config(mode: str, embed_dim: int) -> str:
    if mode == "hash":
        return """provider = "hash"
model_name = "load-harness"
"""
    if mode == "fastembed":
        return f"""provider = "fastembed"
model_name = "all-MiniLM-L6-v2-q"
runtime_dim = {embed_dim}
dim_expansion = "tile"
"""
    if mode == "synthetic_dense":
        return f"""provider = "synthetic_dense"
model_name = "synthetic-dense-{embed_dim}"
"""
    raise ValueError(f"unsupported embedding mode: {mode}")


def write_config(
    path: Path,
    raw_dir: Path,
    index_dir: Path,
    dense_kind: str,
    embedding_mode: str,
    embed_dim: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
    hnsw_exact_candidate_limit: int | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exact_candidate_limit = (
        f"hnsw_exact_candidate_limit = {hnsw_exact_candidate_limit}\n"
        if hnsw_exact_candidate_limit is not None
        else ""
    )
    path.write_text(
        f"""[data]
raw_dir = "{raw_dir}"
index_dir = "{index_dir}"

[ingest]
batch_size = 128
max_chunk_tokens = 512
chunk_overlap_tokens = 64

[embedding]
{embedding_config(embedding_mode, embed_dim)}

[reranker]
provider = "none"
model_name = "rerank-2.5"

[retrieval]
top_k_dense = 20
top_k_bm25 = 20
top_k_rerank = 20
rrf_k = 60
dense_kind = "{dense_kind}"
hnsw_ef_construction = {hnsw_ef_construction}
hnsw_ef_search = {hnsw_ef_search}
{exact_candidate_limit}

[[index]]
id = "help-articles"
connector = "freshdesk"
metadata_indexes = ["portal_id", "status", "folder_id"]

[[index]]
id = "help-offers"
connector = "freshdesk"
metadata_indexes = ["portal_id", "status", "folder_id"]

[[index]]
id = "help-videos"
connector = "youtube"
metadata_indexes = ["portal_id", "playlist_id"]
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--dense-kind", choices=["flat", "hnsw"], required=True)
    parser.add_argument(
        "--embedding-mode",
        choices=["hash", "fastembed", "synthetic_dense"],
        default="hash",
    )
    parser.add_argument("--embed-dim", type=int, default=3072)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=512)
    parser.add_argument("--hnsw-exact-candidate-limit", type=int)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    args = parser.parse_args()
    if args.embed_dim <= 0:
        raise SystemExit("--embed-dim must be a positive integer")
    if args.hnsw_ef_construction <= 0:
        raise SystemExit("--hnsw-ef-construction must be a positive integer")
    if args.hnsw_ef_search <= 0:
        raise SystemExit("--hnsw-ef-search must be a positive integer")
    if args.hnsw_exact_candidate_limit is not None and args.hnsw_exact_candidate_limit <= 0:
        raise SystemExit("--hnsw-exact-candidate-limit must be a positive integer when set")

    article_count, offer_count, video_count = counts(args.chunks)

    articles = [article_record(i, "article") for i in range(article_count)]
    offers = [article_record(i, "offer") for i in range(offer_count)]
    videos = [video_record(i) for i in range(video_count)]

    write_jsonl(args.raw_dir / "help-articles" / "records.jsonl", articles)
    write_jsonl(args.raw_dir / "help-offers" / "records.jsonl", offers)
    write_jsonl(args.raw_dir / "help-videos" / "records.jsonl", videos)
    write_config(
        args.config,
        args.raw_dir,
        args.index_dir,
        args.dense_kind,
        args.embedding_mode,
        args.embed_dim,
        args.hnsw_ef_construction,
        args.hnsw_ef_search,
        args.hnsw_exact_candidate_limit,
    )

    meta = {
        "requested_chunks": args.chunks,
        "records": {
            "help_articles": article_count,
            "help_offers": offer_count,
            "help_videos": video_count,
            "total": article_count + offer_count + video_count,
        },
        "dense_kind": args.dense_kind,
        "embedding_mode": args.embedding_mode,
        "runtime_dim": args.embed_dim if args.embedding_mode in {"fastembed", "synthetic_dense"} else None,
        "dim_expansion": "tile" if args.embedding_mode == "fastembed" else None,
        "raw_dir": str(args.raw_dir),
        "index_dir": str(args.index_dir),
        "config": str(args.config),
    }
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    args.meta.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
