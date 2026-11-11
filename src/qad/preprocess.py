"""Preprocessing fitted on the training domain only."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    """median impute -> standardise -> optional PCA -> clip to [-clip, clip].

    The same transform feeds every model; quantum models map the clipped
    z-scores to rotation angles internally (angle = z * pi / clip).
    """

    def __init__(self, n_components: int | None = None, clip: float = 3.0):
        self.n_components, self.clip = n_components, clip

    def fit(self, X):
        self.imp = SimpleImputer(strategy="median").fit(X)
        Z = self.imp.transform(X)
        self.sc = StandardScaler().fit(Z)
        Z = self.sc.transform(Z)
        self.pca = None
        if self.n_components and self.n_components < Z.shape[1]:
            self.pca = PCA(self.n_components, random_state=0).fit(Z)
            Z = self.pca.transform(Z)
            self.sc2 = StandardScaler().fit(Z)
        return self

    def transform(self, X):
        Z = self.sc.transform(self.imp.transform(X))
        if self.pca is not None:
            Z = self.sc2.transform(self.pca.transform(Z))
        return np.clip(Z, -self.clip, self.clip)
