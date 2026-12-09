"""Method overview figure: data -> crops -> proxy -> pairs -> shared ranker -> loss; evaluation probes."""
import json, cv2, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from common import *

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7, "mathtext.fontset": "stix"})
INK, MUTED, BLUE, ORANGE, GREEN, LINE = "#1a1a1a", "#6b6b6b", "#257de0", "#f47230", "#00a07a", "#c9c9c9"

tr = json.load(open(f"{OUT}/train_meta.json")); eq = json.load(open(f"{OUT}/train_eq_meta.json"))
# a clearly diseased leaf with mid-level v6 coverage
i = sorted(range(len(tr)), key=lambda k: abs(tr[k]["v6"][0] / tr[k]["leaf_px"] - 0.22))[3]
e, q = tr[i], eq[i]
img = cv2.imread(e["path"])[..., ::-1]; m = leaf_mask(e["seg"]); p6 = proxy_v6(cv2.imread(e["path"]), m)
ov = img.copy(); ov[p6] = (0.35 * ov[p6] + 0.65 * np.array([255, 0, 255])).astype(np.uint8)

fig = plt.figure(figsize=(6.3, 2.75))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 63); ax.set_ylim(0, 27.5); ax.axis("off")


def box(x, y, w, h, title, color=LINE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.6", fc="white", ec=color, lw=0.9))
    ax.text(x + w / 2, y + h - 0.9, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK)


def thumb(im, x, y, s, rects=None, rc=BLUE):
    a = fig.add_axes([x / 63, y / 27.5, s / 63, s / 27.5]); a.imshow(im); a.axis("off")
    for (cy, cx, ch, cw) in rects or []:
        a.add_patch(Rectangle((cx, cy), cw, ch, fill=False, ec=rc, lw=0.8))
    return a


def arrow(x0, y0, x1, y1, c=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=c))


# 1 input
box(0.4, 13.2, 9.6, 13.4, "1  Unlabelled leaf")
thumb(img, 1.3, 16.4, 7.8)
ax.text(5.2, 14.6, "PlantVillage image\n+ leaf mask", ha="center", va="center", fontsize=6.3, color=MUTED)
# 2 crops
box(11.2, 13.2, 17.4, 13.4, "2  Eight crops per leaf")
thumb(img, 12.0, 16.4, 7.8, e["crops"][:4], ORANGE)
thumb(img, 20.2, 16.4, 7.8, q["crops"][:4], BLUE)
ax.text(15.9, 14.6, "random size\n(50–85%)", ha="center", va="center", fontsize=6.3, color=ORANGE)
ax.text(24.1, 14.6, "equal size, ECR\n(60% × 60%)", ha="center", va="center", fontsize=6.3, color=BLUE)
# 3 proxy
box(29.8, 13.2, 9.6, 13.4, "3  Lesion proxy")
thumb(ov, 30.7, 16.4, 7.8)
ax.text(34.6, 14.6, "v6 colour rule →\nlesion count n", ha="center", va="center", fontsize=6.3, color=MUTED)
# 4 pairs
box(40.6, 13.2, 22.0, 13.4, "4  Ranking pairs $(x^{+}, x^{-})$")
ax.text(41.6, 22.9, "FvC:", fontsize=6.8, fontweight="bold", color=ORANGE)
ax.text(45.0, 22.9, r"full leaf $\succ$ any crop (exact)", fontsize=6.8, color=INK)
ax.text(45.0, 21.5, "→ also separable by field of view", fontsize=6.3, color=MUTED, style="italic")
ax.text(41.6, 19.4, "CvC:", fontsize=6.8, fontweight="bold", color=INK)
ax.text(45.0, 19.4, r"crop $j \succ$ crop $k$  if  $n_j \geq 1.3\,n_k$", fontsize=6.8, color=INK)
ax.text(45.0, 18.0, "random size → larger crop wins 76%", fontsize=6.3, color=MUTED, style="italic")
ax.text(41.6, 15.9, "ECR:", fontsize=6.8, fontweight="bold", color=BLUE)
ax.text(45.0, 15.9, "CvC on equal-size crops only", fontsize=6.8, color=INK)
ax.text(45.0, 14.5, "→ only lesion content differs", fontsize=6.3, color=BLUE, style="italic")
for x0, x1 in [(10.0, 11.2), (28.6, 29.8), (39.4, 40.6)]: arrow(x0 + 0.15, 19.9, x1 - 0.15, 19.9)

# training row
box(0.4, 0.6, 38.0, 11.2, "5  Training: shared-weight ranker, no disease or severity labels")
for k, (lab, yy) in enumerate([("$x^{+}$", 7.6), ("$x^{-}$", 3.0)]):
    ax.text(2.0, yy, lab, fontsize=8, va="center", color=INK)
    ax.add_patch(FancyBboxPatch((4.2, yy - 1.4), 13.0, 2.8, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#eef4fc", ec=BLUE, lw=0.7))
    ax.text(10.7, yy, "ResNet (ImageNet) → 256 → 1", ha="center", va="center", fontsize=6.6, color=INK)
    arrow(3.0, yy, 4.1, yy)
    ax.text(19.6, yy, ("$s(x^{+})$" if k == 0 else "$s(x^{-})$"), ha="center", va="center", fontsize=7, color=INK)
    arrow(17.3, yy, 18.2, yy)
ax.text(10.7, 5.3, "shared weights", ha="center", va="center", fontsize=6.0, color=BLUE, style="italic")
arrow(21.2, 7.6, 23.6, 5.6); arrow(21.2, 3.0, 23.6, 4.8)
ax.add_patch(FancyBboxPatch((23.8, 3.4), 13.8, 3.6, boxstyle="round,pad=0.1,rounding_size=0.4", fc="#fff4ec", ec=ORANGE, lw=0.7))
ax.text(30.7, 5.95, "margin ranking loss", ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
ax.text(30.7, 4.3, r"$\max(0,\ 0.1 - s(x^{+}) + s(x^{-}))$", ha="center", va="center", fontsize=6.6, color=INK)
arrow(51.6, 13.1, 30.7, 11.95)

# evaluation row
box(39.6, 0.6, 23.0, 11.2, "6  Label-free evaluation")
items = ["Healthy-vs-diseased AUC (400 + 400 leaves)", "Within-species AUC (8 species)", "Framing probe: full vs 70% centre crop",
         "Held-out species (train without tomato)", "Paired bootstrap, 3 seeds"]
for k, t in enumerate(items):
    ax.text(40.8, 8.7 - 1.75 * k, "•  " + t, fontsize=6.4, va="center", color=INK)
arrow(38.55, 5.6, 39.45, 5.6)
plt.savefig("/home/claude/proj/paper/fig/fig0_pipeline.png", dpi=300)
print("ok", e["cls"])
