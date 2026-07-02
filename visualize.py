# backend/visualize.py
import json
import numpy as np
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def get_embedding_space(user_id: str, method: str = "umap", n_components: int = 3) -> dict:
    from db import supabase

    result = (
        supabase.table("code_chunks")
        .select("file, line_start, line_end, child_content, embedding")
        .eq("user_id", user_id)
        .execute()
    )

    if not result.data:
        return {"points": [], "method": method}

    def parse_embedding(raw):
        if isinstance(raw, str):
            return json.loads(raw)
        return raw

    embeddings = np.array([parse_embedding(row["embedding"]) for row in result.data])
    metadatas  = result.data
    documents  = [row["child_content"] for row in result.data]

    if embeddings.shape[0] < 2:
        # UMAP/PCA need at least a couple points to do anything meaningful
        return {"points": [], "method": method}

    if method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(n_components=n_components, random_state=42)
        coords = reducer.fit_transform(embeddings)
        used_method = "umap"
    else:
        reducer = PCA(n_components=n_components)
        coords = reducer.fit_transform(embeddings)
        used_method = "pca"

    points = []
    for i, (coord, meta, doc) in enumerate(zip(coords, metadatas, documents)):
        points.append({
            "id": i,
            "x": float(coord[0]),
            "y": float(coord[1]),
            "z": float(coord[2]) if n_components == 3 else 0.0,
            "file": meta["file"],
            "line_start": meta["line_start"],
            "line_end": meta["line_end"],
            "preview": doc[:150],
        })

    return {"points": points, "method": used_method}