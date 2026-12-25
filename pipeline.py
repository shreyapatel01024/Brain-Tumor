"""Week 2: patient-disjoint splits + preprocessing/augmentation.

Datasets: Cheng/Figshare (.mat) and BRISC 2025 (.jpg/.png), read from week01/manifest.csv.
Usage (from repo root): python week02/pipeline.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
SIZE = 256
LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}
CLASSES = ["meningioma", "glioma", "pituitary", "no_tumor"]


def load_scan(root, row):
    """Return (image, binary mask) for a manifest row from either dataset."""
    path = Path(root) / row["file_path"]
    if path.suffix == ".mat":
        with h5py.File(path, "r") as f:
            image = np.array(f["cjdata"]["image"], dtype=np.float32).T
            mask = (np.array(f["cjdata"]["tumorMask"]).T > 0).astype(np.uint8)
        return image, mask
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    mask = np.zeros_like(image)
    if row["tumor_type"] != "no_tumor":
        raw = cv2.imread(str(Path(root) / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(row["mask_path"])
        mask = (raw > 127).astype(np.uint8)  # removes JPEG-style mask noise
    return image.astype(np.float32), mask


def split_cheng(df):
    """About 70/15/15 split of PATIENTS within each tumor class."""
    rng = np.random.default_rng(SEED)
    patients = df.groupby("patient_id")["tumor_type"].first()
    mapping = {}
    for label, group in patients.groupby(patients):
        ids = rng.permutation(sorted(group.index))
        k = max(1, round(0.15 * len(ids)))
        if len(ids) < 3:
            raise ValueError(f"Too few patients for {label}")
        if len(ids) < 20:
            print(f"WARNING: only {len(ids)} {label} patients, results will be unreliable")
        for i, pid in enumerate(ids):
            mapping[pid] = "test" if i < k else "val" if i < 2 * k else "train"
    return df.assign(split=df["patient_id"].map(mapping))


def split_brisc(df):
    """Keep the official test set; take 15% of train as validation (slice level)."""
    df = df.copy()
    train = df[df["split"] == "train"].sort_values("file_path")
    for _, group in train.groupby("tumor_type"):
        val = group.sample(frac=0.15, random_state=SEED).index
        df.loc[val, "split"] = "val"
    return df


def resize(image, mask):
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    return image, mask


def fit_normalization(train_df, root):
    """Learn clipping limits, mean and std from TRAINING scans only."""
    rng = np.random.default_rng(SEED)
    samples = []
    for _, row in train_df.iterrows():
        image, mask = load_scan(root, row)
        image, _ = resize(image, mask)
        pixels = image[image > 0]
        if pixels.size:
            samples.append(rng.choice(pixels, min(2000, pixels.size), replace=False))
    x = np.concatenate(samples)
    low, high = np.percentile(x, [0.5, 99.5])
    x = np.clip(x, low, high)
    return {"low": float(low), "high": float(high),
            "mean": float(x.mean()), "std": float(x.std())}


def normalize(image, s):
    return (np.clip(image, s["low"], s["high"]) - s["mean"]) / (s["std"] + 1e-8)


def augment(image, mask, rng):
    """Same geometry for image and mask; intensity changes for image only."""
    if rng.random() < 0.5:
        image, mask = np.fliplr(image).copy(), np.fliplr(mask).copy()
    matrix = cv2.getRotationMatrix2D(
        (SIZE / 2, SIZE / 2), rng.uniform(-15, 15), rng.uniform(0.9, 1.1))
    matrix[:, 2] += rng.uniform(-0.05, 0.05, size=2) * SIZE
    image = cv2.warpAffine(image, matrix, (SIZE, SIZE),
                           flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(mask, matrix, (SIZE, SIZE),
                          flags=cv2.INTER_NEAREST, borderValue=0)
    # Applied before normalization, so the background stays 0
    image = image * rng.uniform(0.9, 1.1)
    return image.astype(np.float32), mask


class MRIDataset:
    """Works with torch.utils.data.DataLoader in Week 3."""

    def __init__(self, df, data_dir, stats, train=False):
        self.df = df.reset_index(drop=True)
        self.data_dir, self.stats, self.train = Path(data_dir), stats, train
        self.epoch = 0  # call set_epoch() for new augmentations

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        image, mask = load_scan(self.data_dir, row)
        image, mask = resize(image, mask)
        if self.train:
            key = f"{SEED}-{self.epoch}-{row['file_path']}".encode()
            seed = int(hashlib.sha256(key).hexdigest()[:16], 16)
            image, mask = augment(image, mask, np.random.default_rng(seed))
        image = normalize(image, self.stats).astype(np.float32)
        label = CLASSES.index(row["tumor_type"])
        return image[None], mask[None].astype(np.float32), label


def save_grid(df, data_dir, stats, out_file, n=4):
    rows = df.sample(min(n, len(df)), random_state=SEED).reset_index(drop=True)
    plain = MRIDataset(rows, data_dir, stats)
    aug = MRIDataset(rows, data_dir, stats, train=True)
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False)
    for i in range(len(rows)):
        raw, raw_mask = load_scan(data_dir, rows.loc[i])
        items = [("original", raw, raw_mask),
                 ("resized + normalized", plain[i][0][0], plain[i][1][0]),
                 ("augmented", aug[i][0][0], aug[i][1][0])]
        for ax, (title, img, msk) in zip(axes[i], items):
            ax.imshow(img, cmap="gray")
            if msk.any():
                ax.contour(msk, levels=[0.5], colors="red")
            ax.set_title(f"{title}\n{rows.loc[i, 'tumor_type']}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="week01", help="folder containing manifest.csv")
    ap.add_argument("--out", default="week02/outputs")
    args = ap.parse_args()

    manifest = pd.read_csv(Path(args.data) / "manifest.csv", dtype={"patient_id": str})
    for col in ("file_path", "mask_path"):
        manifest[col] = manifest[col].str.replace("\\", "/")
    manifest = manifest[manifest["usable"]]

    for name, splitter in (("Cheng_Figshare", split_cheng), ("BRISC2025", split_brisc)):
        print(f"\n=== {name} ===")
        df = splitter(manifest[manifest["dataset"] == name])
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)

        hashes = df["file_path"].map(
            lambda p: hashlib.md5((Path(args.data) / p).read_bytes()).hexdigest())
        assert (df.groupby(hashes)["split"].nunique() == 1).all(), "Duplicate across splits"
        if name == "Cheng_Figshare":
            assert (df.groupby("patient_id")["split"].nunique() == 1).all(), "Patient leak"

        for split in ("train", "val", "test"):
            df[df["split"] == split].to_csv(out / f"{split}_manifest.csv", index=False)
        summary = df.groupby(["split", "tumor_type"]).agg(
            slices=("file_path", "count"), patients=("patient_id", "nunique"))
        if name == "BRISC2025":
            summary = summary.drop(columns="patients")  # no patient IDs
        summary.to_csv(out / "split_summary.csv")
        print(summary)

        train_df = df[df["split"] == "train"]
        stats = fit_normalization(train_df, args.data)
        config = {"seed": SEED, "size": SIZE, "normalization": stats}
        (out / "preprocessing.json").write_text(json.dumps(config, indent=2))
        save_grid(train_df, args.data, stats, out / "before_after_grid.png")

        ds = MRIDataset(train_df, args.data, stats, train=True)
        a, b = ds[0], ds[0]
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert set(np.unique(a[1])) <= {0.0, 1.0}, "Mask is not binary"
    print("\nAll checks passed. Files saved in", args.out)


if __name__ == "__main__":
    main()
