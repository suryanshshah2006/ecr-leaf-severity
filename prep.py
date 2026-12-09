"""Build splits, crops, proxy counts and cached uint8 image arrays.
usage: python prep.py SIZE"""
import sys, json, numpy as np, cv2
from common import *

SIZE = int(sys.argv[1])
rng = np.random.default_rng(42)
rows = index()
dis = [r for r in rows if not r["healthy"]]
hea = [r for r in rows if r["healthy"]]
print(len(rows), "images;", len(dis), "diseased;", len(hea), "healthy")

perm_d = rng.permutation(len(dis)); perm_h = rng.permutation(len(hea))
train = [dis[i] for i in perm_d[:500]]                       # pair source, all species
test_d = [dis[i] for i in perm_d[500:900]]                   # 400 diseased test
test_h = [hea[i] for i in perm_h[:400]]                      # 400 healthy test
diag_h = [hea[i] for i in perm_h[400:500]]                   # 100 healthy, shortcut diagnostic
used = {r["path"] for r in train + test_d}
# cross-species: 500 diseased non-tomato images not in test set
xs_pool = [dis[i] for i in perm_d[900:] if dis[i]["species"] != "Tomato"]
train_notomato = xs_pool[:500]
dev = xs_pool[500:700] + [hea[i] for i in perm_h[500:700]]   # proxy-design dev set, disjoint from test


def crop_img(img, c):
    y, x, h, w = c
    return img[y:y + h, x:x + w]


def rs(img):
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def build_pairs(src, name):
    meta, arr = [], np.zeros((len(src), 9, SIZE, SIZE, 3), np.uint8)
    for i, r in enumerate(src):
        img = cv2.imread(r["path"]); m = leaf_mask(r["seg"])
        p1, p5, p6 = proxy_v1(img, m), proxy_v5(img, m), proxy_v6(img, m)
        crops = random_crops(m, 8, rng)
        arr[i, 0] = rs(img)
        e = dict(r, crops=crops, leaf_px=int(m.sum()),
                 v1=[int(p1.sum())] + [int(crop_img(p1, c).sum()) for c in crops],
                 v5=[int(p5.sum())] + [int(crop_img(p5, c).sum()) for c in crops],
                 v6=[int(p6.sum())] + [int(crop_img(p6, c).sum()) for c in crops])
        for j, c in enumerate(crops):
            arr[i, j + 1] = rs(crop_img(img, c))
        meta.append(e)
    np.save(f"{OUT}/{name}_{SIZE}.npy", arr)
    json.dump(meta, open(f"{OUT}/{name}_meta.json", "w"))


def build_eval(src, name, centre=False):
    meta, arr = [], np.zeros((len(src), 2 if centre else 1, SIZE, SIZE, 3), np.uint8)
    for i, r in enumerate(src):
        img = cv2.imread(r["path"]); m = leaf_mask(r["seg"])
        arr[i, 0] = rs(img)
        e = dict(r, leaf_px=int(m.sum()), v1=int(proxy_v1(img, m).sum()), v5=int(proxy_v5(img, m).sum()), v6=int(proxy_v6(img, m).sum()))
        if centre:
            ys, xs = np.where(m); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            H, W = y1 - y0, x1 - x0; ch, cw = int(H * .7), int(W * .7)
            arr[i, 1] = rs(img[y0 + (H - ch) // 2: y0 + (H - ch) // 2 + ch, x0 + (W - cw) // 2: x0 + (W - cw) // 2 + cw])
        meta.append(e)
    np.save(f"{OUT}/{name}_{SIZE}.npy", arr)
    json.dump(meta, open(f"{OUT}/{name}_meta.json", "w"))


build_pairs(train, "train"); print("train done")
build_pairs(train_notomato, "train_notomato"); print("notomato done")
build_eval(test_d + test_h, "test")
build_eval(diag_h, "diag", centre=True)
build_eval(dev, "dev")
print("done")
