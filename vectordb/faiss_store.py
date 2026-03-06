import faiss
import numpy as np

class FaissStore:

    def __init__(self, dim):

        """
        FAISS is used because:

        - extremely fast nearest neighbour search
        - optimized for vector similarity
        - memory efficient
        """

        self.index = faiss.IndexFlatL2(dim)

        self.documents = []

    def add_vectors(self, vectors, docs):

        self.index.add(vectors)

        self.documents.extend(docs)

    def search(self, vector, k=5):

        distances, indices = self.index.search(vector, k)

        return [
            self.documents[i] for i in indices[0]
        ]