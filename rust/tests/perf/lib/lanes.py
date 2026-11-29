"""System-to-lane taxonomy shared by the load and bench summarizers."""

from typing import Any

LANE_TITLES = [
    ("product", "Product Lane"),
    ("ann_lower_bound", "ANN Lower-Bound Lane"),
    ("framework", "Framework Lane"),
]

SYSTEM_LANES = {
    "ragrep": "product",
    "qdrant": "product",
    "milvus": "product",
    "weaviate": "product",
    "chroma": "product",
    "lancedb": "product",
    "vespa": "product",
    "opensearch": "product",
    "pgvector": "product",
    "faiss": "ann_lower_bound",
    "hnswlib": "ann_lower_bound",
    "usearch": "ann_lower_bound",
    "turbovec": "ann_lower_bound",
    "haystack": "framework",
    "llamaindex": "framework",
}


def lane_for(system: str, meta: dict[str, Any] | None = None) -> str:
    if meta is not None and meta.get("lane"):
        return str(meta["lane"])
    base = system.removeprefix("ragrep-")
    return SYSTEM_LANES.get(base, SYSTEM_LANES.get(system, "product"))
