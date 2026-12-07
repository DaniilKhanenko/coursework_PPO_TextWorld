from time import perf_counter

import joblib
import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class CachedEncoder:
    def __init__(self):
        self.cache = {}

    def vectors(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        if missing:
            matrix = self.encode(missing)
            if issparse(matrix):
                matrix = matrix.toarray()
            self.cache.update(zip(missing, np.asarray(matrix, dtype=np.float32)))
        return np.stack([self.cache[text] for text in texts])


class TfidfEncoder(CachedEncoder):
    def __init__(self, ngram_range=(1, 2), max_features=2000):
        super().__init__()
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range, max_features=max_features,
            sublinear_tf=True, norm="l2", dtype=np.float32,
        )

    def fit(self, texts):
        self.vectorizer.fit(texts)
        self.dim = len(self.vectorizer.get_feature_names_out())
        self.cache.clear()
        return self

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.vectorizer.transform(texts).tocsr()

    def save(self, path):
        joblib.dump(self.vectorizer, path)


class MiniLMEncoder(CachedEncoder):
    def __init__(self, cache_dir="artifacts/hf_cache", revision=MODEL_REVISION):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_ID, device="cpu", cache_folder=str(cache_dir),
            revision=revision, token=False,
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(
            texts, batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)


def benchmark_encoder(encoder, texts):
    texts = list(dict.fromkeys(texts))[:256]
    encoder.encode(texts[:2])
    started = perf_counter()
    matrix = encoder.encode(texts)
    seconds = perf_counter() - started
    if issparse(matrix):
        stored = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        zero_fraction = 1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    else:
        stored = matrix.nbytes
        zero_fraction = float(np.mean(matrix == 0))
    return {
        "dimension": encoder.dim,
        "encoding_ms_per_text": seconds * 1000 / len(texts),
        "storage_bytes_per_text": stored / len(texts),
        "zero_fraction": zero_fraction,
    }
