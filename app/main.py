from fastapi import FastAPI
from pydantic import BaseModel

from data.dataset_loader import load_dataset
from embeddings.embedder import Embedder
from vectordb.faiss_store import FaissStore
from clustering.fuzzy_cluster import FuzzyCluster
from cache.semantic_cache import SemanticCache

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

print("Loading dataset...")
documents = load_dataset()

print("Loading embedding model...")
embedder = Embedder()

print("Generating embeddings...")
vectors = embedder.embed_documents(documents)

print("Building FAISS index...")
vector_store = FaissStore(vectors.shape[1])
vector_store.add_vectors(vectors, documents)

print("Running fuzzy clustering...")
cluster_model = FuzzyCluster(15)
cluster_model.fit(vectors)

print("Initializing semantic cache...")
cache = SemanticCache()


@app.post("/query")
def query(req: QueryRequest):

    query_text = req.query

    query_vector = embedder.embed_query(query_text)

    hit, entry, score = cache.lookup(query_vector)

    if hit:

        return {
            "query": query_text,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(score),
            "result": entry["result"],
            "dominant_cluster": entry["cluster"]
        }

    results = vector_store.search(query_vector, 1)

    result_doc = results[0]

    doc_index = documents.index(result_doc)

    cluster = cluster_model.dominant_cluster(doc_index)

    cache.store(query_text, query_vector, result_doc, cluster)

    return {
        "query": query_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(score),
        "result": result_doc,
        "dominant_cluster": cluster
    }


@app.get("/cache/stats")
def cache_stats():

    return cache.stats()


@app.delete("/cache")
def clear_cache():

    cache.clear()

    return {"message": "Cache cleared"}