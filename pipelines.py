from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

from features import HOGTransformer
from deep_features import DINOFeatureExtractor


class _CalibratedSVMFactory:

    def __init__(self, C: float = 1.0, gamma: str | float = "scale", calibrate: bool = True):
        self.C = C
        self.gamma = gamma
        self.calibrate = calibrate

    def build(self) -> ClassifierMixin:
        svm = SVC(C=self.C, kernel="rbf", gamma=self.gamma, probability=not self.calibrate)
        if not self.calibrate:
            return svm
        # Use positional arg to support both old (base_estimator) and new (estimator) sklearn APIs
        return CalibratedClassifierCV(svm, method="sigmoid", cv=3)


class MultiScaleHOGEnsemble(BaseEstimator, ClassifierMixin):

    def __init__(self, scales: List[Tuple[int, int]] | None = None, pca_components: float = 0.95, calibrate: bool = True):
        self.scales = scales or [(256, 256), (192, 192), (128, 128)]
        self.pca_components = pca_components
        self.calibrate = calibrate
        self.models: List[Pipeline] = []

    def fit(self, X: List[np.ndarray], y: np.ndarray):
        self.models = []
        for size in self.scales:
            pipe = Pipeline(
                steps=[
                    ("hog", HOGTransformer(image_size=size)),
                    ("pca", PCA(n_components=self.pca_components, svd_solver="full")),
                    ("clf", _CalibratedSVMFactory(calibrate=self.calibrate).build()),
                ]
            )
            pipe.fit(X, y)
            self.models.append(pipe)
        return self

    def predict_proba(self, X: List[np.ndarray]) -> np.ndarray:
        probs = [m.predict_proba(X) for m in self.models]
        mean_prob = np.mean(probs, axis=0)
        return mean_prob

    def predict(self, X: List[np.ndarray]) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_pipeline1_hog_multiscale() -> MultiScaleHOGEnsemble:
    return MultiScaleHOGEnsemble(scales=[(256, 256), (192, 192), (128, 128)], pca_components=0.95, calibrate=True)


def build_pipeline3_dino_voting() -> Pipeline:

    dino_small = Pipeline(
        steps=[
            ("dino", DINOFeatureExtractor(model_name="vit_small_patch14_dinov2", image_size=518, batch_size=32)),
            ("pca", PCA(n_components=256, svd_solver="full")),
            ("svm", SVC(kernel="rbf", probability=True)),
        ]
    )
    return dino_small


