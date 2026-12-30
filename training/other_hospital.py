"""Takes the test X-rays of both hospitals out of their files. Copyright (c) 2026 Mohammed Aflah. MIT Licence.

Put chestmnist_64.npz (402 MB) and pneumoniamnist_64.npz (21 MB), both from
https://zenodo.org/records/10519652, in training/data, then run
python training/other_hospital.py
node training/other_hospital.mjs
"""

import hashlib
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
MD5 = "9de6cd0b934ebb5b7426cfba5efbae16"
PNEUMONIA = 6  # its place among the 14 labels
NOTHING_FOUND, HAS_PNEUMONIA, OTHER = 0, 1, 2


def main():
    path = DATA / "chestmnist_64.npz"
    with path.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != MD5:
            raise SystemExit("chestmnist_64.npz is damaged or a different version")
    with np.load(path) as sets:
        labels, images = sets["test_labels"].astype(bool), sets["test_images"]
    group = np.where(labels[:, PNEUMONIA], HAS_PNEUMONIA, np.where(labels.any(1), OTHER, NOTHING_FOUND))
    images.tofile(DATA / "other_hospital_images.bin")
    group.astype(np.uint8).tofile(DATA / "other_hospital_groups.bin")
    with np.load(DATA / "pneumoniamnist_64.npz") as sets:
        sets["test_images"].tofile(DATA / "first_hospital_images.bin")
        sets["test_labels"].ravel().astype(np.uint8).tofile(DATA / "first_hospital_groups.bin")
    print(images.shape, "nothing found, pneumonia, other findings:", np.bincount(group))


if __name__ == "__main__":
    main()
