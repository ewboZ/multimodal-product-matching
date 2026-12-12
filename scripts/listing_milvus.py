"""Persist the ArcFace retrieval gallery in Milvus Lite or Milvus Standalone."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from pymilvus import DataType, MilvusClient

HNSW_BUILD = {"M": 32, "efConstruction": 200}
HNSW_EF = 64


class MilvusGallery:
    def __init__(self, uri, dimension, identity, posting_ids, build_vectors,
                 *, classifier_identity, classify_gallery):
        local = "://" not in uri
        if local:
            Path(uri).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(uri=uri)
        version = sha256(f"{identity}:{classifier_identity}".encode()).hexdigest()
        self.name = f"shopee_arcface_category_{version[:24]}"
        self.ntotal = len(posting_ids)
        if not self.client.has_collection(self.name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("posting_id", DataType.VARCHAR, max_length=64)
            schema.add_field("category_id", DataType.INT64)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dimension)
            self.client.create_collection(self.name, schema=schema)
        if self.count() != self.ntotal:
            categories = classify_gallery()
            vectors = build_vectors()
            if vectors.shape != (self.ntotal, dimension) or len(categories) != self.ntotal:
                raise ValueError("Recall vectors do not match the Milvus collection dimensions")
            for start in range(0, self.ntotal, 256):
                chunk = vectors[start:start + 256].tolist()
                self.client.upsert(self.name, [
                    {"id": start + j, "posting_id": str(posting_ids[start + j]), "embedding": embedding,
                     "category_id": int(categories[start + j])}
                    for j, embedding in enumerate(chunk)
                ])
                if start % 5120 == 0:
                    print(f"Milvus import: {min(start + len(chunk), self.ntotal)}/{self.ntotal}", flush=True)
            self.client.flush(self.name)
        if self.count() != self.ntotal:
            raise RuntimeError("Milvus vector count did not match the catalog")
        self.ensure_index(local)
        self.client.load_collection(self.name)
        self.category_ids = np.empty(self.ntotal, dtype=np.int64)
        for start in range(0, self.ntotal, 1024):
            ids = list(range(start, min(start + 1024, self.ntotal)))
            rows = self.client.get(self.name, ids=ids, output_fields=["posting_id", "category_id"])
            if {row["id"]: row["posting_id"] for row in rows} != {i: str(posting_ids[i]) for i in ids}:
                raise ValueError("Stored Milvus IDs do not match the catalog")
            for row in rows:
                self.category_ids[row["id"]] = row["category_id"]
        self.category_counts = Counter(self.category_ids.tolist())
        print(f"Milvus HNSW ready: {self.name} ({self.ntotal} vectors, ef={HNSW_EF})", flush=True)

    def ensure_index(self, local):
        def matches(index):
            return (index.get("index_type") == "HNSW" and index.get("metric_type") == "IP"
                    and all(str(index.get("params", {}).get(key, index.get(key))) == str(value)
                            for key, value in HNSW_BUILD.items()))

        indexes = self.client.list_indexes(self.name, field_name="embedding")
        if indexes:
            existing = self.client.describe_index(self.name, indexes[0])
            if matches(existing):
                return
            self.client.release_collection(self.name)
            self.client.drop_index(self.name, indexes[0])

        params = self.client.prepare_index_params()
        # PyMilvus flattens one level, and Lite 3.2.2 reads the nested wire params.
        options = {"params": HNSW_BUILD} if local else HNSW_BUILD
        params.add_index(field_name="embedding", index_type="HNSW", metric_type="IP", params=options)
        self.client.create_index(self.name, index_params=params)
        if not matches(self.client.describe_index(self.name, "embedding")):
            raise RuntimeError("Milvus did not apply the expected HNSW index parameters")

    def count(self):
        return int(self.client.get_collection_stats(self.name)["row_count"])

    def search(self, query, count, *, category_id=None):
        options = {} if category_id is None else {"filter": f"category_id == {int(category_id)}"}
        hits = self.client.search(
            self.name, data=query.tolist(), anns_field="embedding", limit=count,
            search_params={"metric_type": "IP", "params": {"ef": max(HNSW_EF, count)}}, **options,
        )
        if any(len(row) != count for row in hits):
            if category_id is not None:
                return self.search_category_exact(query, count, category_id)
            raise RuntimeError("Milvus returned fewer results than requested")
        by_score = [sorted(row, key=lambda hit: (-hit["distance"], hit["id"])) for row in hits]
        similarities = np.asarray([[hit["distance"] for hit in row] for row in by_score], dtype=np.float32)
        indices = np.asarray([[hit["id"] for hit in row] for row in by_score], dtype=np.int64)
        return similarities, indices

    def search_category_exact(self, query, count, category_id):
        # Narrow filters can leave too few reachable HNSW candidates.
        ids = np.flatnonzero(self.category_ids == category_id)
        vectors = {}
        for start in range(0, len(ids), 256):
            rows = self.client.get(self.name, ids=ids[start:start + 256].tolist(), output_fields=["embedding"])
            vectors.update((row["id"], row["embedding"]) for row in rows)
        if len(vectors) != len(ids) or len(ids) < count:
            raise RuntimeError("Milvus category rows do not match the catalog")
        scores = query @ np.asarray([vectors[index] for index in ids], dtype=np.float32).T
        ranks = np.argsort(-scores, axis=1, kind="stable")[:, :count]
        return np.take_along_axis(scores, ranks, axis=1), ids[ranks]
