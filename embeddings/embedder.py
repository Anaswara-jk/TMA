from sentence_transformers import SentenceTransformer

class Embedder:

    def __init__(self):

        """
        Model choice: all-MiniLM-L6-v2

        Reasons:
        - lightweight
        - fast inference
        - strong performance for semantic similarity
        - commonly used for search applications
        """

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_documents(self, docs):

        return self.model.encode(docs, show_progress_bar=True)

    def embed_query(self, query):

        return self.model.encode([query])