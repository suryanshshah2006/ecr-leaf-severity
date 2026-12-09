"""Statistical tests on saved test-set scores (no retraining).
- Seed-averaged score per condition (mean of z-scored scores of each seed's selected epoch).
- Paired bootstrap (resampling leaves) for AUC differences between conditions / proxies.
- Wilson 95% CI for framing-probe proportions (100 leaves per seed; pooled over seeds).
- Spearman rho between learned score and proxy lesion % among diseased test leaves.
"""
import json, glob, os, numpy as np
from scipy.stats import spearmanr
from common import *

tm = json.load(open(f"{OUT}/test_meta.json"))
H = np.array([e["healthy"] for e in tm])
prox = {v: np.array([e[v] / e["leaf_px"] for e in tm]) for v in ["v1", "v5", "v6"]}


def runs_of(c):
    out = []
    for f in sorted(glob.glob(f"{OUT}/run_{c}_s*.json")):
        d = json.load(open(f))
        if len(d["epochs"]) < d["args"]["epochs"]: continue
        be = max(range(len(d["epochs"])), key=lambda i: d["epochs"][i]["val_acc"])  # first best, as in training
        out.append(d["epochs"][be])
    return out


def zavg(rs):
    S = [np.array(r["scores"]) for r in rs]
    return np.mean([(s - s.mean()) / s.std() for s in S], 0)


def auc_fast(s, idx_p, idx_n):
    # rank-based AUC (Mann-Whitney), ties averaged
    from scipy.stats import rankdata
    x = np.concatenate([s[idx_p], s[idx_n]]); r = rankdata(x)
    n1, n0 = len(idx_p), len(idx_n)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


P_IDX, N_IDX = np.where(~H)[0], np.where(H)[0]
rng = np.random.default_rng(0)
BOOT = [(rng.choice(P_IDX, len(P_IDX)), rng.choice(N_IDX, len(N_IDX))) for _ in range(2000)]


def paired(sa, sb):
    d0 = auc_fast(sa, P_IDX, N_IDX) - auc_fast(sb, P_IDX, N_IDX)
    ds = np.array([auc_fast(sa, p, n) - auc_fast(sb, p, n) for p, n in BOOT])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), p=float(max(p, 1 / len(BOOT))))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


conds = ["A", "B", "C", "D", "E", "F", "H", "I", "J40", "J80", "K", "L", "V", "R50A", "R50I"]
SC = {c: zavg(runs_of(c)) for c in conds if runs_of(c)}
res = dict(auc_seedavg={c: float(auc_fast(s, P_IDX, N_IDX)) for c, s in SC.items()}, tests={}, framing={}, spearman={})
pairs = [("I", "H"), ("I", "E"), ("H", "E"), ("E", "D"), ("D", "A"), ("I", "A"), ("R50I", "R50A"), ("I", "J40"), ("I", "J80"), ("I", "K")]
for a, b in pairs:
    if a in SC and b in SC: res["tests"][f"{a}-{b}"] = paired(SC[a], SC[b])
for c in ["I", "H", "E", "R50I"]:
    if c in SC: res["tests"][f"{c}-proxy_v6"] = paired(SC[c], prox["v6"])
res["tests"]["proxy_v6-proxy_v1"] = paired(prox["v6"], prox["v1"])
if "V" in SC:
    res["tests"]["V-proxy_v1"] = paired(SC["V"], prox["v1"]); res["tests"]["V-D"] = paired(SC["V"], SC["D"]) if "D" in SC else None
# tomato-only paired tests (209 test leaves)
SPc = np.array([e["species"] for e in tm]); TOM = SPc == "Tomato"
TP, TN = np.where((~H) & TOM)[0], np.where(H & TOM)[0]
rt = np.random.default_rng(1); BT = [(rt.choice(TP, len(TP)), rt.choice(TN, len(TN))) for _ in range(2000)]
def paired_t(sa, sb):
    d0 = auc_fast(sa, TP, TN) - auc_fast(sb, TP, TN); ds = np.array([auc_fast(sa, p, n) - auc_fast(sb, p, n) for p, n in BT])
    lo, hi = np.percentile(ds, [2.5, 97.5]); p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return dict(diff=float(d0), lo=float(lo), hi=float(hi), p=float(max(p, 1 / len(BT))))
res["tomato"] = {c: float(auc_fast(SC[c], TP, TN)) for c in SC}
res["tomato"]["proxy_v6"] = float(auc_fast(prox["v6"], TP, TN)); res["tomato"]["proxy_v1"] = float(auc_fast(prox["v1"], TP, TN))
res["tomato_tests"] = {}
for a, b in [("L", "proxy_v6"), ("L", "I"), ("F", "E"), ("V", "proxy_v1"), ("L", "F")]:
    if a in SC and (b in SC or b.startswith("proxy")):
        res["tomato_tests"][f"{a}-{b}"] = paired_t(SC[a], prox[b[6:]] if b.startswith("proxy") else SC[b])
# framing: pooled count over seeds (100 probe leaves per seed)
for c in conds:
    rs = runs_of(c)
    if not rs: continue
    k = int(round(sum(r["shortcut"] * 100 for r in rs))); n = 100 * len(rs)
    res["framing"][c] = dict(k=k, n=n, p=k / n, ci=wilson(k, n))
# Spearman within diseased leaves: learned score vs proxy lesion %
for c in ["A", "E", "H", "I", "V", "L", "R50I"]:
    if c in SC:
        res["spearman"][c] = {v: float(spearmanr(SC[c][~H], prox[v][~H]).correlation) for v in ["v1", "v6"]}
res["spearman"]["proxy_v1_vs_v6"] = float(spearmanr(prox["v1"][~H], prox["v6"][~H]).correlation)
json.dump(res, open(f"{OUT}/stats.json", "w"), indent=1)
for k, v in res["tests"].items(): print(k, {kk: round(vv, 4) for kk, vv in v.items()})
for k, v in res["framing"].items(): print("framing", k, v["k"], v["n"], [round(x, 3) for x in v["ci"]])
print("spearman", json.dumps(res["spearman"]))
print("seedavg", {k: round(v, 3) for k, v in res["auc_seedavg"].items()})
