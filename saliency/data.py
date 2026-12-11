"""
Loading the Saliency4ASD dataset (Duan et al., ICME 2019 Grand Challenge).

Folder layout after extracting `TrainingData.7z` from Zenodo (record 13960426):

    TrainingData/
        Images/<id>.png            300 natural images (from MIT1003)
        TD_FixMaps/<id>_s.png      fixation density, typically developing children (1 deg Gaussian)
        ASD_FixMaps/<id>_s.png     fixation density, children with autism
        TD/TD_scanpath_<id>.txt    raw fixations: Idx, x, y, duration (ms); Idx restarts at 0 for each child
        ASD/ASD_scanpath_<id>.txt
"""
from pathlib import Path
import numpy as np
from PIL import Image

GROUPS = ("TD", "ASD")


def image_ids(root):
    root = Path(root)
    return sorted(int(p.stem) for p in (root / "Images").glob("*.png"))


def load_image(root, i):
    return np.array(Image.open(Path(root) / "Images" / f"{i}.png").convert("RGB"))


def load_density(root, i, group):
    d = np.array(Image.open(Path(root) / f"{group}_FixMaps" / f"{i}_s.png").convert("L"), dtype=np.float32)
    return d / max(d.sum(), 1e-12)


def load_fixations(root, i, group, shape):
    """Return a DataFrame-like dict of fixations that fall inside the image.

    Keys: x, y (int pixel coords), duration (ms), observer (index of the child within this image).
    """
    a = np.loadtxt(Path(root) / group / f"{group}_scanpath_{i}.txt", delimiter=",", skiprows=1, ndmin=2)
    idx, x, y, dur = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    observer = np.cumsum(np.r_[1, (np.diff(idx) <= 0).astype(int)]) - 1      # Idx restarts -> new child
    h, w = shape[:2]
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    keep = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    return {"x": xi[keep], "y": yi[keep], "duration": dur[keep], "observer": observer[keep],
            "n_total": len(x), "n_observers": int(observer.max() + 1) if len(observer) else 0}


def fixation_map(fix, shape):
    m = np.zeros(shape[:2], dtype=bool)
    m[fix["y"], fix["x"]] = True
    return m


def load_all(root, max_side=None):
    """Load every image, density map and fixation set into memory.

    max_side: if given, images and maps are downscaled so that the longer side is `max_side` pixels and
    fixation coordinates are rescaled accordingly (all metrics are then computed at this resolution).
    """
    root = Path(root)
    out = {}
    for i in image_ids(root):
        img = load_image(root, i)
        h0, w0 = img.shape[:2]
        scale = 1.0 if max_side is None else min(1.0, max_side / max(h0, w0))
        size = (max(1, round(w0 * scale)), max(1, round(h0 * scale)))
        rec = {"image": np.array(Image.fromarray(img).resize(size, Image.BICUBIC)) if scale < 1 else img, "scale": scale}
        for g in GROUPS:
            d = load_density(root, i, g)
            if scale < 1:
                d = np.array(Image.fromarray(d).resize(size, Image.BILINEAR), dtype=np.float32)
                d /= max(d.sum(), 1e-12)
            rec[f"dens_{g}"] = d
            f = load_fixations(root, i, g, (h0, w0))
            if scale < 1:
                f["x"] = np.minimum((f["x"] * scale).astype(int), size[0] - 1)
                f["y"] = np.minimum((f["y"] * scale).astype(int), size[1] - 1)
            rec[f"fix_{g}"] = f
            rec[f"fixmap_{g}"] = fixation_map(f, rec["image"].shape)
        out[i] = rec
    return out
