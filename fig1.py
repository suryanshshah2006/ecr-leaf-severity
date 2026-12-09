import json, cv2, numpy as np
from common import *
dev = json.load(open(f"{OUT}/dev_meta.json"))
pct = lambda e, v: e[v] / e["leaf_px"]
dis = [e for e in dev if not e["healthy"]]; hea = [e for e in dev if e["healthy"]]
# diseased leaf where v6 >> v1 (yellowing missed by v1); healthy leaves where v5 fires most
a = sorted(dis, key=lambda e: pct(e, "v1") - pct(e, "v6"))[3]
b = sorted(dis, key=lambda e: -pct(e, "v1"))[10]
c, d = sorted(hea, key=lambda e: -pct(e, "v5"))[2], sorted(hea, key=lambda e: -pct(e, "v5"))[15]
rows = []
for e in [a, b, c, d]:
    img = cv2.imread(e["path"]); m = leaf_mask(e["seg"])
    def ov(p):
        o = img.copy(); o[p] = (0.35 * o[p] + 0.65 * np.array([255, 0, 255])).astype(np.uint8); return o
    rows.append(np.hstack([img, ov(proxy_v1(img, m)), ov(proxy_v5(img, m)), ov(proxy_v6(img, m))]))
    print(e["cls"], {v: round(pct(e, v), 3) for v in ["v1", "v5", "v6"]})
g = np.vstack(rows)
cv2.imwrite("paper/fig/fig1_proxies.png", g)
