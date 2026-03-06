from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:

    def __init__(self, threshold=0.85):

        """
        threshold determines when two queries are
        semantically similar enough to reuse results.

        Lower threshold
        -> higher cache hits
        -> risk of incorrect reuse

        Higher threshold
        -> fewer hits
        -> more accurate reuse
        """

        self.threshold = threshold

        self.entries = []

        self.hit_count = 0

        self.miss_count = 0

    def lookup(self, vector):

        best_score = 0

        best_entry = None

        for entry in self.entries:

            score = cosine_similarity(
                vector,
                entry["vector"]
            )[0][0]

            if score > best_score:

                best_score = score

                best_entry = entry

        if best_score >= self.threshold:

            self.hit_count += 1

            return True, best_entry, best_score

        self.miss_count += 1

        return False, None, best_score

    def store(self, query, vector, result, cluster):

        self.entries.append({
            "query": query,
            "vector": vector,
            "result": result,
            "cluster": cluster
        })

    def stats(self):

        total = self.hit_count + self.miss_count

        return {
            "total_entries": len(self.entries),
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": self.hit_count / total if total else 0
        }

    def clear(self):

        self.entries = []

        self.hit_count = 0

        self.miss_count = 0