import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S = json.load(open("/home/claude/proj/out/summary.json"))
runs, cond = S["runs"], S["cond"]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.linewidth": 0.6})
BLUE, GRAY, INK, MUTED = "#257de0", "#6b6b6b", "#1a1a1a", "#8a8a8a"
learned = [("A", "FvC"), ("B", "FvC + v5 filter"), ("C", "FvC + v6 filter"), ("D", "FvC + CvC (v1)"),
           ("E", "FvC + CvC (v6)"), ("H", "CvC, random size (v6)"), ("I", "ECR: CvC, equal size (v6)")]
proxies = [("proxy_v5", "Proxy v5 alone"), ("proxy_v1", "Proxy v1 alone"), ("proxy_v6", "Proxy v6 alone")]
rows = [(k, l, "L") for k, l in learned if k in cond] + [(k, l, "P") for k, l in proxies]
fig, ax = plt.subplots(figsize=(3.45, 0.24 * len(rows) + 0.55))
for i, (k, lab, kind) in enumerate(rows):
    y = len(rows) - 1 - i
    if kind == "L":
        vals = [r["auc"] for n, r in runs.items() if n.startswith(k + "_")]
        ax.scatter(vals, [y] * len(vals), s=14, facecolor="white", edgecolor=BLUE, linewidth=0.9, zorder=3)
        ax.scatter([np.mean(vals)], [y], s=30, color=BLUE, marker="|", linewidth=1.6, zorder=4)
        ax.text(0.985, y, f"{np.mean(vals):.3f}", va="center", ha="right", fontsize=7, color=INK, transform=ax.get_yaxis_transform())
    else:
        c = cond[k]; lo, hi = c["ci"]
        ax.plot([lo, hi], [y, y], color=GRAY, linewidth=1.0, zorder=2)
        ax.scatter([c["auc"]], [y], s=18, marker="D", color=GRAY, zorder=3)
        ax.text(0.985, y, f"{c['auc']:.3f}", va="center", ha="right", fontsize=7, color=INK, transform=ax.get_yaxis_transform())
ax.axvline(0.5, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
ax.axhline(len(proxies) - 0.5, color="#d0d0d0", linewidth=0.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows][::-1])
ax.set_xlim(0.35, 1.0); ax.set_xlabel("Healthy-vs-diseased AUC (800 test leaves)")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.5); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.tick_params(length=2, width=0.5)
plt.tight_layout(pad=0.3)
plt.savefig("/home/claude/proj/paper/fig/fig2_auc.png", dpi=300)

# epoch curves for A, D, E, H
fig, ax = plt.subplots(figsize=(3.45, 1.9))
col = {"A": "#257de0", "D": "#f47230", "E": "#00b894", "I": "#c2185b"}
names = {"A": "A: FvC", "D": "D: FvC + CvC (v1)", "E": "E: FvC + CvC (v6)", "I": "I: ECR"}
for k in ["A", "D", "E", "I"]:
    R = [r["auc_by_epoch"] for n, r in runs.items() if n.startswith(k + "_")]
    if not R: continue
    m = np.mean(R, 0); ax.plot(range(1, 11), m, color=col[k], linewidth=1.5, label=names[k])

ax.axhline(cond["proxy_v6"]["auc"], color=GRAY, linewidth=0.8, linestyle=(0, (3, 2)), label="Proxy v6 alone")
ax.legend(loc="lower right", fontsize=6.5, frameon=False, ncol=2, handlelength=1.5)
ax.set_xlim(1, 10); ax.set_ylim(0.32, 0.93); ax.set_xticks(range(1, 11)); ax.set_xlabel("Epoch"); ax.set_ylabel("H-vs-D AUC")
ax.grid(axis="y", color="#e6e6e6", linewidth=0.5); ax.set_axisbelow(True)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.tick_params(length=2, width=0.5)
plt.tight_layout(pad=0.3)
plt.savefig("/home/claude/proj/paper/fig/fig3_epochs.png", dpi=300)

# proxy figure with column labels
import matplotlib.image as mpimg
g = mpimg.imread("/home/claude/proj/paper/fig/fig1_proxies.png")
fig, ax = plt.subplots(figsize=(3.45, 3.62))
ax.imshow(g); ax.set_xticks([128, 384, 640, 896]); ax.set_xticklabels(["Image", "v1", "v5", "v6"])
ax.set_yticks([128, 384, 640, 896]); ax.set_yticklabels(["Peach,\nbact. spot", "Peach,\nbact. spot", "Soybean,\nhealthy", "Soybean,\nhealthy"], fontsize=7)
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
plt.tight_layout(pad=0.2)
plt.savefig("/home/claude/proj/paper/fig/fig1_proxies_labeled.png", dpi=300)
print("ok")
