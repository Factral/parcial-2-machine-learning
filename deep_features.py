from __future__ import annotations

from typing import Iterable, List

import numpy as np
import torch
import timm
from sklearn.base import BaseEstimator, TransformerMixin
import cv2


def _get_device() -> torch.device:

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


class DINOFeatureExtractor(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2",
        image_size: int = 224,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.image_size = image_size
        self.batch_size = batch_size
        self.device_str = device
        self._model = None
        self._device = None

    def _ensure_model(self) -> None:

        if self._model is not None:
            return
        self._device = torch.device(self.device_str) if self.device_str else _get_device()
        # Create with pretrained head to avoid state_dict mismatches, then reset classifier
        self._model = timm.create_model(self.model_name, pretrained=True)
        # Reset to feature mode after loading weights
        if hasattr(self._model, "reset_classifier"):
            self._model.reset_classifier(0, global_pool="avg")
        self._model.eval()
        self._model.to(self._device)

        # Normalization params for ImageNet
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self._device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self._device).view(1, 3, 1, 1)

    def fit(self, X: Iterable[np.ndarray], y=None):
        self._ensure_model()
        return self

    def transform(self, X: Iterable[np.ndarray]) -> np.ndarray:

        self._ensure_model()
        arrays: List[np.ndarray] = []
        imgs: List[np.ndarray] = list(X)
        with torch.no_grad():
            for i in range(0, len(imgs), self.batch_size):
                batch = imgs[i : i + self.batch_size]
                tensors: List[torch.Tensor] = []
                for img in batch:
                    # img is z-scored. Convert to [0,1] then to 8-bit range approx, then back to tensor
                    img01 = (img - img.min()) / (img.max() - img.min() + 1e-8)
                    img_u8 = (img01 * 255.0).astype(np.uint8)
                    img3 = np.stack([img_u8, img_u8, img_u8], axis=2)
                    img3 = np.ascontiguousarray(img3)
                    # Resize to model size

                    img3 = cv2.resize(img3, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
                    t = torch.from_numpy(img3).to(self._device).float() / 255.0  # HWC in [0,1]
                    t = t.permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW
                    tensors.append(t)
                if not tensors:
                    continue
                batch_t = torch.cat(tensors, dim=0)
                batch_t = (batch_t - self._mean) / self._std
                # Use forward_features + forward_head(pre_logits=True) for consistent embeddings
                feats = self._model.forward_features(batch_t)
                emb = self._model.forward_head(feats, pre_logits=True)  # NxD
                arrays.append(emb.detach().cpu().numpy().astype(np.float32))
            return np.vstack(arrays)


