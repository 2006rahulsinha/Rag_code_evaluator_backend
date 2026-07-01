# backend/visualize.py
import numpy as np
from sklearn.decomposition import PCA
from query import get_collection

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def get_embedding_space(method: str = "umap", n_components: int = 3) -> dict:
    collection = get_collection()
    data = collection.get(include=["embeddings", "metadatas", "documents"])

    embeddings = np.array(data["embeddings"])
    metadatas = data["metadatas"]
    documents = data["documents"]

    if method == "umap" and HAS_UMAP:
        reducer = umap.UMAP(n_components=n_components, random_state=42)
        coords = reducer.fit_transform(embeddings)
    else:
        reducer = PCA(n_components=n_components)
        coords = reducer.fit_transform(embeddings)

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

    return {"points": points, "method": method if method == "umap" and HAS_UMAP else "pca"}