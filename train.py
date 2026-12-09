"""Self-supervised severity ranker. usage:
python train.py NAME --proxy v1|v5|v6 [--filter] [--cvc] [--seed S] [--split image|pair] [--train train|train_notomato]
"""
import argparse, json, time, numpy as np, torch, torch.nn as nn
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--proxy", default="v1")
ap.add_argument("--filter", action="store_true"); ap.add_argument("--cvc", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--split", default="image")
ap.add_argument("--train", default="train"); ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--arch", default="resnet18"); ap.add_argument("--size", type=int, default=160)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--nofvc", action="store_true"); ap.add_argument("--nopretrain", action="store_true"); ap.add_argument("--savemodel", action="store_true")
A = ap.parse_args()
torch.manual_seed(A.seed); rng = np.random.default_rng(A.seed)
torch.set_num_threads(2)

X = np.load(f"{OUT}/{A.train}_{A.size}.npy", mmap_mode="r")
meta = json.load(open(f"{OUT}/{A.train}_meta.json"))
N = len(meta)


def pairs_for(i):
    """(hi, lo) index pairs within leaf i; 0 = full image, 1..8 = crops."""
    c = meta[i][A.proxy]; out = []
    for j in range(1, 9):
        if A.nofvc: break
        if not A.filter or (c[0] >= 1.3 * c[j] and c[0] - c[j] >= 5):
            out.append((0, j))
    if A.cvc:
        for j in range(1, 9):
            for k in range(1, 9):
                if j != k and c[j] >= 1.3 * c[k] and c[j] > c[k]:
                    out.append((j, k))
    return out


P = [pairs_for(i) for i in range(N)]
perm = rng.permutation(N)
if A.split == "image":
    tr_leaf, va_leaf = perm[:int(.8 * N)], perm[int(.8 * N):]
    tr = [(i, p) for i in tr_leaf for p in P[i]]; va = [(i, p) for i in va_leaf for p in P[i]]
else:  # per-pair split (original protocol): crops of one leaf can land in both
    allp = [(i, p) for i in range(N) for p in P[i]]
    q = rng.permutation(len(allp)); cut = int(.8 * len(allp))
    tr = [allp[k] for k in q[:cut]]; va = [allp[k] for k in q[cut:]]

MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1); STD_T = torch.tensor(STD).view(1, 3, 1, 1)


def batch_tensor(a):
    t = torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(0, 3, 1, 2).float() / 255
    return (t - MEAN_T) / STD_T


model = Ranker(A.arch, pretrained=not A.nopretrain); opt = torch.optim.Adam(model.parameters(), lr=A.lr)
loss_fn = nn.MarginRankingLoss(margin=0.1)


def run_pairs(pairs, train):
    """Group pairs by leaf so each image is forwarded once per step."""
    by = {}
    for i, (h, l) in pairs: by.setdefault(i, []).append((h, l))
    leaves = list(by);
    if train: rng.shuffle(leaves)
    tot, correct, n = 0.0, 0, 0
    model.train(train)
    for b in range(0, len(leaves), 8):
        L = leaves[b:b + 8]
        need = sorted({(i, k) for i in L for pr in by[i] for k in pr})
        pos = {key: n_ for n_, key in enumerate(need)}
        imgs = batch_tensor(np.stack([X[i, k] for i, k in need]))
        hi = torch.tensor([pos[(i, h)] for i in L for h, l in by[i]])
        lo = torch.tensor([pos[(i, l)] for i in L for h, l in by[i]])
        with torch.set_grad_enabled(train):
            s = model(imgs)
            loss = loss_fn(s[hi], s[lo], torch.ones(len(hi)))
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(hi); correct += (s[hi] > s[lo]).sum().item(); n += len(hi)
    return tot / n, correct / n


@torch.no_grad()
def score(arr):
    model.eval(); out = []
    for b in range(0, len(arr), 64):
        out.append(model(batch_tensor(np.asarray(arr[b:b + 64]))).numpy())
    return np.concatenate(out)


Te = np.load(f"{OUT}/test_{A.size}.npy", mmap_mode="r"); tmeta = json.load(open(f"{OUT}/test_meta.json"))
Dg = np.load(f"{OUT}/diag_{A.size}.npy", mmap_mode="r")


def evaluate():
    s = score(Te[:, 0]); h = np.array([e["healthy"] for e in tmeta])
    sp = np.array([e["species"] for e in tmeta])
    full = score(Dg[:, 0]); crop = score(Dg[:, 1])
    return dict(scores=s.tolist(), auc=auc_pairs(s[~h], s[h]),
                tomato_auc=auc_pairs(s[(~h) & (sp == "Tomato")], s[h & (sp == "Tomato")]),
                shortcut=float((full > crop).mean()))


import os, sys
log = dict(args=vars(A), n_train_pairs=len(tr), n_val_pairs=len(va), epochs=[])
best = -1; start = 1
CK = f"{OUT}/ckpt_{A.name}.pt"
if os.path.exists(CK):  # resume
    ck = torch.load(CK, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); torch.set_rng_state(ck["torch_rng"])
    rng.bit_generator.state = ck["np_rng"]; log = ck["log"]; best = ck["best"]; start = len(log["epochs"]) + 1
DEADLINE = float(os.environ.get("DEADLINE", "1e18")); EPSEC = float(os.environ.get("EPSEC", "130"))
for ep in range(start, A.epochs + 1):
    if time.time() + EPSEC > DEADLINE:
        print(f"{A.name} pausing before ep{ep}", flush=True); sys.exit(3)
    t = time.time()
    trl, tra = run_pairs(tr, True); val, vaa = run_pairs(va, False)
    ev = evaluate()
    rec = dict(epoch=ep, train_loss=trl, train_acc=tra, val_loss=val, val_acc=vaa, sec=time.time() - t, **ev)
    if vaa > best:
        best = vaa; log["best_epoch"] = ep
        if A.savemodel: torch.save(model.state_dict(), f"{OUT}/model_{A.name}.pt")
    log["epochs"].append(rec)
    print(f"{A.name} ep{ep} trl {trl:.4f} val_acc {vaa:.3f} test_auc {ev['auc']:.3f} tomato {ev['tomato_auc']:.3f} shortcut {ev['shortcut']:.2f} {time.time()-t:.0f}s", flush=True)
    json.dump(log, open(f"{OUT}/run_{A.name}.json", "w"))
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), torch_rng=torch.get_rng_state(),
                    np_rng=rng.bit_generator.state, log=log, best=best), CK)
if os.path.exists(CK): os.remove(CK)
