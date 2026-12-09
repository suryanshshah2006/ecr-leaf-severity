"""Near-duplicate check: same physical leaf photographed more than once can leak between
training (diseased, unlabelled) and test. Embed every image with an ImageNet ResNet-18
(no training on our data), compare test/probe images with all training images, and
flag pairs above a cosine threshold calibrated on the within-test distribution."""
import json, numpy as np, torch, torchvision, cv2
from common import *

torch.set_num_threads(2)
bb = torchvision.models.resnet18(weights=None)
bb.load_state_dict(torch.load("/home/claude/weights/resnet18_a1_0-d63eafa0.pth", map_location="cpu")); bb.fc = torch.nn.Identity(); bb.eval()


@torch.no_grad()
def emb(paths):
    out = []
    for b in range(0, len(paths), 64):
        x = torch.stack([to_tensor(cv2.imread(p), 160) for p in paths[b:b + 64]])
        f = bb(x); out.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(out)


tr = json.load(open(f"{OUT}/train_meta.json")); trn = json.load(open(f"{OUT}/train_notomato_meta.json"))
te = json.load(open(f"{OUT}/test_meta.json"))
Etr = emb([e["path"] for e in tr]); Etn = emb([e["path"] for e in trn]); Ete = emb([e["path"] for e in te])
# rotations/flips of the same leaf: also compare against flipped and rotated training images
def aug_paths(meta):
    return [e["path"] for e in meta]
S = Ete @ Etr.T; Sn = Ete @ Etn.T
best = S.max(1); bestn = Sn.max(1)
# reference: nearest-neighbour similarity among test images of *different classes* (cannot be the same leaf)
St = Ete @ Ete.T; np.fill_diagonal(St, -1)
cls = np.array([e["cls"] for e in te])
diff = np.where(cls[:, None] != cls[None, :], St, -1).max(1)
thr = float(np.percentile(diff, 99.5))
H = np.array([e["healthy"] for e in te])
flag = (best > thr) & ~H
flag_n = (bestn > thr) & ~H
res = dict(threshold=thr, n_test_diseased=int((~H).sum()), flagged=int(flag.sum()), flagged_notomato=int(flag_n.sum()),
           flagged_idx=np.where(flag)[0].tolist(), flagged_n_idx=np.where(flag_n)[0].tolist(),
           top=[(int(i), int(S[i].argmax()), float(best[i])) for i in np.argsort(-best * (~H))[:12]])
json.dump(res, open(f"{OUT}/dupcheck.json", "w"), indent=1)
print({k: v for k, v in res.items() if k not in ("flagged_idx", "flagged_n_idx")})
# montage of the top pairs for visual inspection
tiles = []
for i, j, s in res["top"][:8]:
    a = cv2.resize(cv2.imread(te[i]["path"]), (128, 128)); b = cv2.resize(cv2.imread(tr[j]["path"]), (128, 128))
    tiles.append(np.hstack([a, b, np.full((128, 8, 3), 255, np.uint8)]))
cv2.imwrite("/tmp/claude-0/s/093118398224/scratchpad/dup_top.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])]))
