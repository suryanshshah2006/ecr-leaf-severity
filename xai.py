"""Explainability: where do FvC (A), random-size CvC (H) and ECR (I) models look?
Grad-CAM (layer4) and occlusion sensitivity on unseen test leaves, plus quantitative scores:
  LE  (lesion enrichment)  = share of saliency on proxy-lesion pixels / lesion share of leaf area  (>1: focuses on lesions)
  CS  (context share)      = share of saliency on background + 12-px leaf border band            (high: framing cues)
Sanity check (Adebayo et al.): Grad-CAM after re-initialising layer4 + head should decorrelate from the trained map."""
import json, numpy as np, torch, cv2, copy
from scipy.stats import spearmanr, wilcoxon
from common import *

torch.set_num_threads(2); torch.manual_seed(0)
te = json.load(open(f"{OUT}/test_meta.json"))
rng = np.random.default_rng(1)
dis = [e for e in te if not e["healthy"] and 0.05 <= e["v6"] / e["leaf_px"] <= 0.6]
hea = [e for e in te if e["healthy"]]
dis = [dis[i] for i in rng.choice(len(dis), min(120, len(dis)), replace=False)]
hea = [hea[i] for i in rng.choice(len(hea), 60, replace=False)]
SZ = 160


def load(name):
    m = Ranker("resnet18", pretrained=False); m.load_state_dict(torch.load(f"{OUT}/model_{name}.pt", map_location="cpu")); m.eval(); return m


MODELS = {"A": load("XA_s0"), "H": load("XH_s0"), "I": load("XI_s0")}


def gradcam(m, x, layer="layer4"):
    feats = {}
    h1 = getattr(m.bb, layer).register_forward_hook(lambda mod, i, o: feats.__setitem__("a", o))
    s = m(x[None]); m.zero_grad(); a = feats["a"]; a.retain_grad(); s.sum().backward(); h1.remove()
    w = a.grad.mean((2, 3), keepdim=True); cam = torch.relu((w * a).sum(1))[0].detach().numpy()
    return cv2.resize(cam, (256, 256), interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def occlusion(m, x, p=32, st=16):
    base = m(x[None]).item(); H = (SZ - p) // st + 1; out = np.zeros((SZ, SZ)); cnt = np.zeros((SZ, SZ))
    xs = []
    pos = [(i * st, j * st) for i in range(H) for j in range(H)]
    for (r, c) in pos:
        y = x.clone(); y[:, r:r + p, c:c + p] = 0; xs.append(y)
    sc = torch.cat([m(torch.stack(xs[k:k + 32])) for k in range(0, len(xs), 32)]).numpy()
    for (r, c), v in zip(pos, sc):
        out[r:r + p, c:c + p] += max(base - v, 0); cnt[r:r + p, c:c + p] += 1
    return cv2.resize(out / np.maximum(cnt, 1), (256, 256), interpolation=cv2.INTER_LINEAR)


def regions(e):
    img = cv2.imread(e["path"]); m = leaf_mask(e["seg"])
    er = cv2.erode(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    context = ~er  # background + 12-px border band
    return img, m, context, proxy_v6(img, m), proxy_v1(img, m)


def scores(sal, m, context, les):
    t = sal.sum() + 1e-12
    cs = sal[context].sum() / t
    le = (sal[les].sum() / max(sal[m].sum(), 1e-12)) / max(les.sum() / m.sum(), 1e-12) if les.sum() > 0 else np.nan
    return cs, le


res = {k: {"cs_dis": [], "le6": [], "le1": [], "cs_hea": [], "occ_cs_dis": [], "occ_le6": [], "l3_cs_dis": [], "l3_le6": [], "l3_le1": []} for k in MODELS}
area_context = []
keep_maps = {}
for idx, e in enumerate(dis):
    img, m, ctx, l6, l1 = regions(e); x = to_tensor(img, SZ); area_context.append(ctx.mean())
    for k, M in MODELS.items():
        g = gradcam(M, x); cs, le6 = scores(g, m, ctx, l6); _, le1 = scores(g, m, ctx, l1)
        res[k]["cs_dis"].append(cs); res[k]["le6"].append(le6); res[k]["le1"].append(le1)
        g3 = gradcam(M, x, "layer3"); c3, l36 = scores(g3, m, ctx, l6); _, l31 = scores(g3, m, ctx, l1)
        res[k]["l3_cs_dis"].append(c3); res[k]["l3_le6"].append(l36); res[k]["l3_le1"].append(l31)
        if idx < 60:
            o = occlusion(M, x); ocs, ole = scores(o, m, ctx, l6); res[k]["occ_cs_dis"].append(ocs); res[k]["occ_le6"].append(ole)
        if idx < 3: keep_maps[(idx, k)] = g
for idx, e in enumerate(hea):
    img, m, ctx, l6, l1 = regions(e); x = to_tensor(img, SZ)
    for k, M in MODELS.items():
        g = gradcam(M, x); cs, _ = scores(g, m, ctx, l6); res[k]["cs_hea"].append(cs)
        if idx < 1: keep_maps[("h", k)] = g

# sanity check: re-initialise layer4 + head of ECR, compare Grad-CAM maps (Spearman over pixels)
R = copy.deepcopy(MODELS["I"])
for mod in list(R.bb.layer4.modules()) + list(R.head.modules()):
    if hasattr(mod, "reset_parameters"): mod.reset_parameters()
san = []
for e in dis[:30]:
    img = cv2.imread(e["path"]); x = to_tensor(img, SZ)
    a = gradcam(MODELS["I"], x)[::8, ::8].ravel(); b = gradcam(R, x)[::8, ::8].ravel()
    san.append(spearmanr(a, b).correlation)

summ = {"n_dis": len(dis), "n_hea": len(hea), "context_area_share": float(np.mean(area_context)), "sanity_rho": float(np.nanmean(san))}
for k in MODELS:
    summ[k] = {m: [float(np.nanmean(v)), float(np.nanstd(v))] for m, v in res[k].items()}
for a, b in [("I", "A"), ("I", "H")]:
    for met in ["cs_dis", "le6", "le1", "cs_hea", "occ_cs_dis", "occ_le6", "l3_cs_dis", "l3_le6", "l3_le1"]:
        x, y = np.array(res[a][met]), np.array(res[b][met]); ok = ~(np.isnan(x) | np.isnan(y))
        summ[f"wilcoxon_{a}_{b}_{met}"] = float(wilcoxon(x[ok], y[ok]).pvalue)
json.dump(summ, open(f"{OUT}/xai.json", "w"), indent=1)
print(json.dumps(summ, indent=1))

# figure: 3 diseased leaves + 1 healthy leaf; columns: image with v6 lesions, FvC, random-size CvC, ECR
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7})
rows = [(dis[i], i) for i in range(3)] + [(hea[0], "h")]
fig, axs = plt.subplots(len(rows), 4, figsize=(3.4, 3.55))
for r, (e, key) in enumerate(rows):
    img = cv2.imread(e["path"])[..., ::-1]; m = leaf_mask(e["seg"]); l6 = proxy_v6(cv2.imread(e["path"]), m)
    ov = img.copy(); ov[l6] = (0.4 * ov[l6] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    axs[r, 0].imshow(ov)
    for c, k in enumerate(["A", "H", "I"]):
        g = keep_maps[(key, k)]; g = g / (g.max() + 1e-12)
        axs[r, c + 1].imshow(img); axs[r, c + 1].imshow(g, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
    for c in range(4): axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
    axs[r, 0].set_ylabel("healthy" if key == "h" else e["species"].split("_")[0].replace(",", ""), fontsize=6.5)
for c, t in enumerate(["Image + v6 lesions", "FvC (A)", "Random-size CvC (H)", "ECR (I)"]):
    axs[0, c].set_title(t, fontsize=6.5)
plt.tight_layout(pad=0.15, w_pad=0.1, h_pad=0.1)
plt.savefig("/home/claude/proj/paper/fig/fig5_gradcam.png", dpi=300)
