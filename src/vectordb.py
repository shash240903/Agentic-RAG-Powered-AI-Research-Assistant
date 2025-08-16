from typing import List, Dict, Any, Tuple
import os, json, uuid
from pathlib import Path
from tqdm import tqdm

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

STORE_DIR = "store"
INDEX_PATH = os.path.join(STORE_DIR, "faiss.index")
META_PATH = os.path.join(STORE_DIR, "meta.jsonl")

class VectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.meta: List[Dict[str, Any]] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.embedder.encode(texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        return embs.astype("float32")

    def ingest_dir(self, data_dir: str, chunk_size: int = 800, chunk_overlap: int = 120):
        paths = []
        for root, _, files in os.walk(data_dir):
            for f in files:
                if f.lower().endswith((".md", ".txt")):
                    paths.append(os.path.join(root, f))

        all_chunks = []
        all_meta = []
        for p in tqdm(paths, desc="Reading"):
            text = Path(p).read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_text(text, chunk_size, chunk_overlap)
            for i, ch in enumerate(chunks):
                sid = f"S{len(all_meta)+1}"
                all_chunks.append(ch)
                all_meta.append({
                    "id": sid,
                    "source_path": os.path.relpath(p),
                    "chunk_index": i
                })

        embs = self._embed(all_chunks)
        dim = embs.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embs)
        self.meta = all_meta

        os.makedirs(STORE_DIR, exist_ok=True)
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m) + "\n")

    def load(self):
        if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
            raise FileNotFoundError("Vector store not found. Run ingest first.")
        self.index = faiss.read_index(INDEX_PATH)
        self.meta = [json.loads(line) for line in open(META_PATH, "r", encoding="utf-8")]

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_emb = self._embed([query])
        D, I = self.index.search(q_emb, top_k)
        results = []
        for rank, idx in enumerate(I[0].tolist()):
            if idx == -1: 
                continue
            m = self.meta[idx].copy()
            m["score"] = float(D[0][rank])
            results.append(m)
        return results

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - chunk_overlap
        if i <= 0:
            break
    return chunks
