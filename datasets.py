from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
from preprocessing import preprocess_roi

import os
import cv2
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


LABEL_MAP = {"ok_front": 0, "def_front": 1}


def _list_images_in_class(dir_path: str) -> List[str]:
    exts = {".jpeg"}
    files = []
    for root, _, names in os.walk(dir_path):
        for n in names:
            if os.path.splitext(n.lower())[1] in exts:
                files.append(os.path.join(root, n))
    files.sort()
    return files


def discover_dataset(root_dir: str) -> Tuple[List[str], List[int]]:

    # Flat layout: <root_dir>/{ok_front,def_front}/*.jpeg
    samples: List[str] = []
    labels: List[int] = []

    for cls_name, label in LABEL_MAP.items():
        cls_dir = os.path.join(root_dir, cls_name)
        files = _list_images_in_class(cls_dir)
        samples.extend(files)
        labels.extend([label] * len(files))

    return np.array(samples), np.array(labels)

@dataclass
class DatasetSplits:
    X_train: List[np.ndarray]
    y_train: np.ndarray
    X_val: List[np.ndarray]
    y_val: np.ndarray
    X_test: List[np.ndarray]
    y_test: np.ndarray


def load_grayscale(path: str) -> np.ndarray:
    return  cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def prepare_splits(
    root_dir: str,
    val_size: float = 0.10,
    test_size: float = 0.20,
    random_state: int = 42,
    preprocess_output_size: Tuple[int, int] | None = None,
) -> DatasetSplits:

    paths, y = discover_dataset(root_dir)

    splitter_test = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(splitter_test.split(paths, y))
    paths_tv, paths_test = paths[train_val_idx], paths[test_idx]
    y_tv, y_test = y[train_val_idx], y[test_idx]

    splitter_inner = StratifiedShuffleSplit(
        n_splits=1, test_size=val_size / (1.0 - test_size), random_state=random_state
    )
    tr_idx, val_idx = next(splitter_inner.split(paths_tv, y_tv))
    tr_paths, val_paths = paths_tv[tr_idx], paths_tv[val_idx]
    tr_y, val_y = y_tv[tr_idx], y_tv[val_idx]

    X_train = [preprocess_roi(load_grayscale(p), preprocess_output_size) for p in tr_paths]
    X_val = [preprocess_roi(load_grayscale(p), preprocess_output_size) for p in val_paths]
    X_test = [preprocess_roi(load_grayscale(p), preprocess_output_size) for p in paths_test]

    return DatasetSplits(X_train, tr_y, X_val, val_y, X_test, y_test)


