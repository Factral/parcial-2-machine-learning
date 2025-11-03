from __future__ import annotations

import math
from typing import Iterable, List, Tuple

import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.filters import gabor
from skimage.util import view_as_blocks
from sklearn.base import BaseEstimator, TransformerMixin
from joblib import Parallel, delayed
import cv2
import mahotas as mh


class HOGTransformer(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        image_size: Tuple[int, int] = (256, 256),
        pixels_per_cell: Tuple[int, int] = (8, 8),
        cells_per_block: Tuple[int, int] = (2, 2),
        orientations: int = 9,
        n_jobs: int = -1,
    ) -> None:
        self.image_size = image_size
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.orientations = orientations
        self.n_jobs = n_jobs

    def fit(self, X: Iterable[np.ndarray], y=None):  # noqa: D401
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:

        def _process(img: np.ndarray) -> np.ndarray:
            if img.ndim != 2:
                raise ValueError("HOGTransformer expects grayscale images")
            # Inputs are already in [0,1]; resize directly
            img_res = cv2.resize(img.astype(np.float32), (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
            feat = hog(
                img_res,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                visualize=False,
                feature_vector=True,
                block_norm="L2-Hys",
            )
            return feat.astype(np.float32)

        feats = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(_process)(img) for img in X)
        return np.vstack(feats)


class LBPTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, grid: Tuple[int, int] = (16, 16), P: int = 8, R: int = 1, n_jobs: int = -1) -> None:
        self.grid = grid
        self.P = P
        self.R = R
        self.n_jobs = n_jobs

    def fit(self, X: Iterable[np.ndarray], y=None):
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:

        gh, gw = self.grid
        n_bins = 59  # uniform patterns P=8

        def _process(img: np.ndarray) -> np.ndarray:
            img01 = np.clip(img, 0, 1).astype(np.float32)
            h, w = img01.shape
            cell_h, cell_w = h // gh, w // gw
            img_c = img01[: gh * cell_h, : gw * cell_w]
            lbp = local_binary_pattern(img_c, self.P, self.R, method="uniform")
            lbp = np.clip(lbp, 0, n_bins - 1).astype(np.int32)
            blocks = view_as_blocks(lbp, block_shape=(cell_h, cell_w))  # (gh, gw, cell_h, cell_w)
            blocks = blocks.reshape(gh * gw, cell_h * cell_w)
            hists = np.apply_along_axis(lambda v: np.bincount(v, minlength=n_bins) / float(v.size), 1, blocks)
            return hists.astype(np.float32).ravel()

        feats = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(_process)(img) for img in X)
        return np.vstack(feats)


class GLCMTransformer(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        grid: Tuple[int, int] = (8, 8),
        distances: Tuple[int, ...] = (1,),
        angles: Tuple[float, ...] = (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4),
        properties: Tuple[str, ...] = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"),
        levels: int = 32,
        n_jobs: int = -1,
    ) -> None:
        self.grid = grid
        self.distances = distances
        self.angles = angles
        self.properties = properties
        self.levels = levels
        self.n_jobs = n_jobs

    def fit(self, X: Iterable[np.ndarray], y=None):
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:

        gh, gw = self.grid

        def _process(img: np.ndarray) -> np.ndarray:
            img_u8 = (np.clip(img, 0, 1) * 255.0).astype(np.uint8)
            h, w = img_u8.shape
            cell_h, cell_w = h // gh, w // gw
            img_c = img_u8[: gh * cell_h, : gw * cell_w]
            blocks = view_as_blocks(img_c, block_shape=(cell_h, cell_w))  # (gh, gw, cell_h, cell_w)
            blocks = blocks.reshape(gh * gw, cell_h, cell_w)
            # Haralick features per block, averaged across directions
            feats = [mh.features.haralick(b, return_mean=True).astype(np.float32).ravel() for b in blocks]
            return np.concatenate(feats)

        feats = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(_process)(img) for img in X)
        return np.vstack(feats)


class GaborTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, grid: Tuple[int, int] = (8, 8), n_scales: int = 5, n_orientations: int = 8, n_jobs: int = -1) -> None:
        self.grid = grid
        self.n_scales = n_scales
        self.n_orientations = n_orientations
        self.n_jobs = n_jobs

    def fit(self, X: Iterable[np.ndarray], y=None):
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:

        gh, gw = self.grid

        def _process(img: np.ndarray) -> np.ndarray:
            imgf = img.astype(np.float32)
            h, w = imgf.shape
            cell_h, cell_w = h // gh, w // gw
            # Energy pooling per orientation (sum of squared magnitude across scales)
            orient_maps: List[np.ndarray] = []
            for o in range(self.n_orientations):
                theta = o * np.pi / self.n_orientations
                energy = np.zeros_like(imgf, dtype=np.float32)
                for s in range(self.n_scales):
                    frequency = 0.4 / (2 ** s)
                    real, imag = gabor(imgf, frequency=frequency, theta=theta)
                    mag2 = real.astype(np.float32) ** 2 + imag.astype(np.float32) ** 2
                    energy += mag2
                # Fast block average via area interpolation
                energy_ds = cv2.resize(energy, (gw, gh), interpolation=cv2.INTER_AREA)
                orient_maps.append(energy_ds)
            feat = np.stack(orient_maps, axis=0).reshape(self.n_orientations * gh * gw)
            return feat.astype(np.float32)

        feats = Parallel(n_jobs=self.n_jobs, prefer="threads")(delayed(_process)(img) for img in X)
        return np.vstack(feats)


