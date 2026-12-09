"""Shared pieces: data index, leaf masks, lesion proxies, crops, model, scoring."""
import os, json, random, glob
import numpy as np
import cv2
import torch, torch.nn as nn, torchvision

ROOT = "/home/claude/data/pv/raw"
OUT = "/home/claude/proj/out"
os.makedirs(OUT, exist_ok=True)


def index():
    """Return list of dicts: path, seg_path, cls, species, healthy."""
    rows = []
    for cdir in sorted(glob.glob(f"{ROOT}/color/*")):
        cls = os.path.basename(cdir)
        species = cls.split("___")[0]
        healthy = cls.endswith("healthy")
        for p in sorted(glob.glob(cdir + "/*")):
            stem = os.path.splitext(os.path.basename(p))[0]
            s = f"{ROOT}/segmented/{cls}/{stem}_final_masked.jpg"
            if os.path.exists(s):
                rows.append(dict(path=p, seg=s, cls=cls, species=species, healthy=healthy))
    return rows


def leaf_mask(seg_path):
    """Leaf mask from PlantVillage's provided segmented image (black background)."""
    s = cv2.imread(seg_path)
    m = (s.max(axis=2) > 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # keep largest component, fill holes
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        m = (lab == k).astype(np.uint8)
    return m.astype(bool)


def proxy_v1(img_bgr, mask):
    """Baseline single-cue proxy: hue outside the green band."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    return ((h < 25) | (h > 95)) & mask


def proxy_v5(img_bgr, mask):
    """Multi-cue proxy: hue OR low saturation OR LAB a* shift, cleaned."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    h, s, a = hsv[..., 0], hsv[..., 1], lab[..., 1]
    m = (((h < 25) | (h > 95)) | (s < 60) | (a > 140)) & mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 25
    return keep[lab_]


def proxy_v6(img_bgr, mask):
    """Corrected multi-cue proxy: v5 without the saturation cue, hue band widened to catch yellowing."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    h, a = hsv[..., 0], lab[..., 1]
    m = (((h < 35) | (h > 95)) | (a > 140)) & mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 25
    return keep[lab_]


def random_crops(mask, k, rng):
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    H, W = y1 - y0, x1 - x0
    out = []
    for _ in range(k):
        fh, fw = rng.uniform(0.5, 0.85), rng.uniform(0.5, 0.85)
        ch, cw = max(8, int(H * fh)), max(8, int(W * fw))
        cy = y0 + rng.integers(0, max(1, H - ch + 1))
        cx = x0 + rng.integers(0, max(1, W - cw + 1))
        out.append((int(cy), int(cx), int(ch), int(cw)))
    return out


MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(img_bgr, size):
    im = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255
    return torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1).copy())


class Ranker(nn.Module):
    def __init__(self, arch="resnet18", pretrained=True):
        super().__init__()
        bb = getattr(torchvision.models, arch)(weights=None)
        if pretrained:
            w = {"resnet18": "resnet18_a1_0-d63eafa0.pth", "resnet50": "resnet50_a1_0-14fe96d1.pth"}[arch]
            sd = torch.load(f"/home/claude/weights/{w}", map_location="cpu")
            bb.load_state_dict(sd)
        d = bb.fc.in_features
        bb.fc = nn.Identity()
        self.bb = bb
        self.head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.bb(x)).squeeze(1)


def auc_pairs(pos, neg):
    """P(pos > neg) with ties = 0.5, over all pos x neg pairs."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def boot_ci(pos, neg, n=1000, seed=0):
    r = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    v = [auc_pairs(r.choice(pos, len(pos)), r.choice(neg, len(neg))) for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
