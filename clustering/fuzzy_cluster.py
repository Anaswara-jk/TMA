import numpy as np
import skfuzzy as fuzz

class FuzzyCluster:

    def __init__(self, n_clusters=15):

        """
        We choose 15 clusters instead of 20 because:

        The labelled dataset categories overlap semantically.

        Example:
        politics + guns
        computers + hardware

        Using fewer clusters captures broader semantic themes.
        """

        self.n_clusters = n_clusters

    def fit(self, embeddings):

        data = embeddings.T

        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            self.n_clusters,
            m=2,
            error=0.005,
            maxiter=1000
        )

        self.centers = cntr

        self.membership = u

    def dominant_cluster(self, index):

        return int(np.argmax(self.membership[:, index]))

    def membership_distribution(self, index):

        return self.membership[:, index]