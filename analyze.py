import json, glob, os, numpy as np
from common import *

tm = json.load(open(f"{OUT}/test_meta.json"))
H = np.array([e["healthy"] for e in tm]); SP = np.array([e["species"] for e in tm])
both = [s for s in set(SP) if (H & (SP == s)).sum() >= 5 and ((~H) & (SP == s)).sum() >= 5]


def within_species(s):
    v = [auc_pairs(s[(~H) & (SP == k)], s[H & (SP == k)]) for k in both]
    w = [min((H & (SP == k)).sum(), ((~H) & (SP == k)).sum()) for k in both]
    return float(np.average(v, weights=w))


def sub30(s, n=500, seed=0):
    r = np.random.default_rng(seed); pi, ni = np.where(~H)[0], np.where(H)[0]
    v = [auc_pairs(s[r.choice(pi, 30, False)], s[r.choice(ni, 30, False)]) for _ in range(n)]
    return float(np.std(v)), float(np.min(v)), float(np.max(v))


runs = {}
for f in sorted(glob.glob(f"{OUT}/run_*.json")):
    d = json.load(open(f)); name = os.path.basename(f)[4:-5]
    if len(d["epochs"]) < d["args"]["epochs"]: continue
    be = d["best_epoch"]; E = d["epochs"]; b = E[be - 1]; s = np.array(b["scores"])
    runs[name] = dict(best_epoch=be, val_acc=b["val_acc"], auc=b["auc"], ci=boot_ci(s[~H], s[H]),
                      within=within_species(s), tomato=b["tomato_auc"], shortcut=b["shortcut"],
                      auc_last=E[-1]["auc"], auc_min=min(e["auc"] for e in E), auc_max=max(e["auc"] for e in E),
                      auc_by_epoch=[e["auc"] for e in E], val_by_epoch=[e["val_acc"] for e in E],
                      trl_by_epoch=[e["train_loss"] for e in E], sub30=sub30(s),
                      n_train_pairs=d["n_train_pairs"], val_all=[e["val_acc"] for e in E])

cond = {}
for c in ["A","B","C","D","E","F","G","H","I","J40","J80","K","L","V","R50A","R50I"]:
    rs = [v for k, v in runs.items() if k.startswith(c + "_")]
    if not rs: continue
    agg = lambda k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
    cond[c] = dict(n=len(rs), **{k: agg(k) for k in ["auc", "within", "tomato", "shortcut", "val_acc", "auc_last", "auc_min", "auc_max"]},
                   pairs=rs[0]["n_train_pairs"])
# proxy-only baselines on the same test set
for v in ["v1", "v5", "v6"]:
    s = np.array([e[v] / e["leaf_px"] for e in tm])
    cond["proxy_" + v] = dict(auc=auc_pairs(s[~H], s[H]), ci=boot_ci(s[~H], s[H]), within=within_species(s),
                              tomato=auc_pairs(s[(~H) & (SP == "Tomato")], s[H & (SP == "Tomato")]), sub30=sub30(s))
# per-species AUC: proxies and mean over seeds of selected conditions
def per_sp(sc):
    return {k: auc_pairs(sc[(~H) & (SP == k)], sc[H & (SP == k)]) for k in both}
persp = {"counts": {k: [int((H & (SP == k)).sum()), int(((~H) & (SP == k)).sum())] for k in both}}
for v in ["v1", "v6"]:
    persp["proxy_" + v] = per_sp(np.array([e[v] / e["leaf_px"] for e in tm]))
for c in ["A", "E", "I"]:
    R = [per_sp(np.array(json.load(open(f"{OUT}/run_{n}.json"))["epochs"][r["best_epoch"] - 1]["scores"])) for n, r in runs.items() if n.startswith(c + "_")]
    if R: persp[c] = {k: float(np.mean([r[k] for r in R])) for k in both}
json.dump(dict(runs=runs, cond=cond, species=both, persp=persp), open(f"{OUT}/summary.json", "w"), indent=1)
for k, v in cond.items():
    print(k, {kk: (np.round(vv, 3).tolist() if not isinstance(vv, int) else vv) for kk, vv in v.items()})
