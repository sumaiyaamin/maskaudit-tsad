"""PCA reconstruction detector (CPU baseline). Fit on filled, scaled training data."""
import numpy as np
from sklearn.decomposition import PCA


class PCARecon:
    def __init__(self, n_components=0.95):
        self.pca = PCA(n_components=n_components, svd_solver="full")

    def fit(self, X):
        self.pca.fit(X)
        return self

    def reconstruct(self, X):
        return self.pca.inverse_transform(self.pca.transform(X))
