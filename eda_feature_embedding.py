"""特徴側の埋め込み(ml_7): 88特徴を Cramér's V 距離で UMAP。
連関が強い特徴ほど近く配置 → 束=冗長(B)/機能的依存(C)の候補。色=領域。"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import umap

values = pd.read_csv("cldf/values.csv", low_memory=False)
params = pd.read_csv("cldf/parameters.csv", dtype={"Chapter_ID": str})
chap   = pd.read_csv("cldf/chapters.csv", dtype={"ID": str, "Area_ID": str})
areas  = pd.read_csv("cldf/areas.csv", dtype={"ID": str})
ar = areas.set_index("ID")["Name"]; ch = chap.set_index("ID")["Area_ID"]
params["Area"] = params["Chapter_ID"].map(ch).map(ar)
pa = params.set_index("ID")["Area"]

wide = values.pivot_table(index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")
cov = wide.notna().sum(axis=0)
F = cov[cov >= 300].index.tolist()


def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.size == 0:
        return np.nan
    n = t.values.sum()
    exp = np.outer(t.sum(1), t.sum(0)) / n
    chi2 = (((t - exp) ** 2) / exp).values.sum()
    r, c = t.shape
    return np.sqrt((chi2 / n) / (min(r, c) - 1)) if min(r, c) > 1 else np.nan


m = len(F)
V = np.eye(m)
for i in range(m):
    for j in range(i + 1, m):
        s = wide[[F[i], F[j]]].dropna()
        v = cramers_v(s[F[i]], s[F[j]]) if len(s) > 50 else 0.0
        V[i, j] = V[j, i] = (0.0 if np.isnan(v) else v)
Dfeat = 1.0 - V
np.fill_diagonal(Dfeat, 0.0)

E = umap.UMAP(n_components=2, metric="precomputed", n_neighbors=8,
              min_dist=0.3, random_state=0).fit_transform(Dfeat)
area_of = np.array([pa.get(f, "?") for f in F])

fig, ax = plt.subplots(figsize=(13, 11))
for a in sorted(set(area_of)):
    p = area_of == a
    ax.scatter(E[p, 0], E[p, 1], s=80, alpha=.8, label=a)
for i, f in enumerate(F):
    ax.annotate(f, (E[i, 0], E[i, 1]), fontsize=6, alpha=.7)
ax.legend(fontsize=9, markerscale=1.3, title="領域")
ax.set_title("特徴側UMAP: 連関(Cramér's V)が強い特徴ほど近い\n"
             "→ 束=冗長(B)/機能的依存(C)の候補。色=領域", fontsize=13)
fig.tight_layout()
fig.savefig("figures/ml_7_feature_embedding.png", dpi=120, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_7_feature_embedding.png")
