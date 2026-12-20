"""
Clustering models for user segmentation.
"""

from sklearn.cluster import KMeans


class ClusteringModel:
    def __init__(self, n_clusters=3):
        self.model = KMeans(n_clusters=n_clusters, n_init=10)

    def fit_predict(self, data):
        return self.model.fit_predict(data)
