"""(1) Anomaly-detection baselines on PlantVillage: distance from healthy reference leaves using
    frozen ImageNet ResNet-18 features. Global kNN (pooled features) and PatchCore-style
    (patch memory bank from layer2+layer3, score = max patch NN distance). These use a set of
    known-healthy leaves, i.e. one-class supervision that ECR does not use.
(2) Field-image test on PlantDoc (no training on PlantDoc): seed-0 FvC, random-size CvC and ECR
    models and the colour proxies (computed over the whole image, no leaf mask)."""
import json, glob, os, numpy as np, torch, torchvision, cv2
from common import *
from scipy.stats import rankdata
torch.set_num_threads(2); rng = np.random.default_rng(5)

def auc(s, y):  # y=1 diseased
    s = np.asarray(s); y = np.asarray(y).astype(bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def boot(s, y, n=1000):
    s, y = np.asarray(s), np.asarray(y).astype(bool); P, N = np.where(y)[0], np.where(~y)[0]; r = np.random.default_rng(0)
    v = [auc(np.r_[s[r.choice(P, len(P))], s[r.choice(N, len(N))]], np.r_[np.ones(len(P)), np.zeros(len(N))]) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

res = {}
# ---------------- (1) anomaly baselines on PlantVillage test ----------------
bb = torchvision.models.resnet18(weights=None)
bb.load_state_dict(torch.load("/home/claude/weights/resnet18_a1_0-d63eafa0.pth", map_location="cpu")); bb.eval()
feats = {}
bb.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o)); bb.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))

@torch.no_grad()
def embed(paths, size=160):
    G, Pt = [], []
    for b in range(0, len(paths), 32):
        x = torch.stack([to_tensor(cv2.imread(p), size) for p in paths[b:b + 32]]); bb(x)
        l2 = torch.nn.functional.avg_pool2d(feats["l2"], 3, 1, 1); l3 = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(feats["l3"], 3, 1, 1), size=l2.shape[-2:], mode="bilinear")
        f = torch.cat([l2, l3], 1)  # B x 384 x 20 x 20
        G.append(torch.nn.functional.normalize(f.mean((2, 3)), dim=1).numpy()); Pt.append(f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, f.shape[1]).numpy().astype(np.float32))
    return np.concatenate(G), np.concatenate(Pt)

te = json.load(open(f"{OUT}/test_meta.json")); used = set(e["path"] for e in te)
for f in ["diag", "dev"]: used |= set(e["path"] for e in json.load(open(f"{OUT}/{f}_meta.json")))
allrows = index(); ref = [r for r in allrows if r["healthy"] and r["path"] not in used]
ref = [ref[i] for i in rng.choice(len(ref), 300, replace=False)]   # 300 held-out healthy reference leaves
yte = np.array([0 if e["healthy"] else 1 for e in te]); spte = np.array([e["species"] for e in te])
Gr, Pr = embed([r["path"] for r in ref]); Gt, Ptt = embed([e["path"] for e in te])
# global kNN (k=5) cosine distance
sim = Gt @ Gr.T; knn = 1 - np.sort(sim, 1)[:, -5:].mean(1)
# PatchCore-lite: random 10% coreset of reference patches, score = max over test patches of NN distance
bank = Pr.reshape(-1, Pr.shape[-1]); bank = bank[rng.choice(len(bank), len(bank) // 10, replace=False)]
B = torch.from_numpy(bank)
pc = []
for i in range(len(Ptt)):
    d = torch.cdist(torch.from_numpy(Ptt[i]), B).min(1).values; pc.append(float(d.max()))
pc = np.array(pc)
def within(s):
    ks = [k for k in set(spte) if ((spte == k) & (yte == 0)).sum() >= 5 and ((spte == k) & (yte == 1)).sum() >= 5]
    v = [auc(s[spte == k], yte[spte == k]) for k in ks]; w = [min(((spte == k) & (yte == 0)).sum(), ((spte == k) & (yte == 1)).sum()) for k in ks]
    return float(np.average(v, weights=w))
res["pv_anomaly"] = {"knn": dict(auc=auc(knn, yte), ci=boot(knn, yte), within=within(knn)),
                     "patchcore": dict(auc=auc(pc, yte), ci=boot(pc, yte), within=within(pc)), "n_ref": len(ref)}
print("PV anomaly", json.dumps(res["pv_anomaly"]), flush=True)

# ---------------- (2) PlantDoc field images ----------------
HEALTHY = {"Apple leaf", "Bell_pepper leaf", "Blueberry leaf", "Cherry leaf", "Peach leaf", "Raspberry leaf", "Soyabean leaf", "Strawberry leaf", "Tomato leaf", "grape leaf"}
pd = []
for split in ["train", "test"]:
    for d in sorted(glob.glob(f"/home/claude/data/plantdoc/{split}/*")):
        c = os.path.basename(d)
        for p in sorted(glob.glob(d + "/*")):
            if cv2.imread(p) is not None: pd.append((p, c, 0 if c in HEALTHY else 1, c.split()[0].lower().replace("soyabean", "soybean")))
ypd = np.array([x[2] for x in pd]); sppd = np.array([x[3] for x in pd])

def load(name):
    m = Ranker("resnet18", pretrained=False); m.load_state_dict(torch.load(f"{OUT}/model_{name}.pt", map_location="cpu")); m.eval(); return m

@torch.no_grad()
def score(m, paths):
    out = []
    for b in range(0, len(paths), 32):
        out.append(m(torch.stack([to_tensor(cv2.imread(p), 160) for p in paths[b:b + 32]])).numpy())
    return np.concatenate(out)

paths = [x[0] for x in pd]; pdres = {"n": len(pd), "n_healthy": int((ypd == 0).sum()), "n_diseased": int((ypd == 1).sum())}
def within_pd(s):
    ks = [k for k in set(sppd) if ((sppd == k) & (ypd == 0)).sum() >= 10 and ((sppd == k) & (ypd == 1)).sum() >= 10]
    v = [auc(s[sppd == k], ypd[sppd == k]) for k in ks]; w = [min(((sppd == k) & (ypd == 0)).sum(), ((sppd == k) & (ypd == 1)).sum()) for k in ks]
    return float(np.average(v, weights=w)), sorted(ks)
for name, key in [("XA_s0", "A"), ("XH_s0", "H"), ("XI_s0", "I")]:
    s = score(load(name), paths); w, ks = within_pd(s); pdres[key] = dict(auc=auc(s, ypd), ci=boot(s, ypd), within=w)
pdres["species_within"] = ks
for v, f in [("v1", proxy_v1), ("v6", proxy_v6)]:
    s = []
    for p in paths:
        im = cv2.imread(p); im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA); m = np.ones(im.shape[:2], bool)
        s.append(f(im, m).mean())
    s = np.array(s); w, _ = within_pd(s); pdres["proxy_" + v] = dict(auc=auc(s, ypd), ci=boot(s, ypd), within=w)
# anomaly kNN on PlantDoc using the same PlantVillage healthy references (domain shift)
Gp, _ = embed(paths); kp = 1 - np.sort(Gp @ Gr.T, 1)[:, -5:].mean(1); w, _ = within_pd(kp)
pdres["knn_pv_ref"] = dict(auc=auc(kp, ypd), ci=boot(kp, ypd), within=w)
res["plantdoc"] = pdres
print("PlantDoc", json.dumps(pdres), flush=True)
json.dump(res, open(f"{OUT}/baselines.json", "w"), indent=1)
