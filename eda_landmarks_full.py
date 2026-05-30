"""16ランドマークを軸に ml_5 / ml_6 / ml_8 を作り直す。
背景=薄いグレー、ランドマーク=語順(81A)で色分けした星+ラベル。"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

# ---- 16ランドマーク（id: 表示名）。語順・形態型・大陸を網羅 ----
LM = {
    "jpn": "日本語", "kor": "韓国語", "tur": "トルコ語", "hin": "ヒンディー語",
    "eng": "英語", "ger": "ドイツ語", "rus": "ロシア語", "fre": "フランス語",
    "mnd": "中国語", "fin": "フィンランド語", "bsq": "バスク語",
    "aeg": "アラビア語", "swa": "スワヒリ語", "ind": "インドネシア語",
    "qim": "ケチュア語", "nht": "ナワトル語",
    "prs": "ペルシャ語", "ukr": "ウクライナ語", "pol": "ポーランド語",
    "spa": "スペイン語", "por": "ポルトガル語", "grk": "ギリシャ語", "rom": "ルーマニア語",
}

values = pd.read_csv("cldf/values.csv", low_memory=False)
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)
codes  = pd.read_csv("cldf/codes.csv")
code_label = codes.set_index("ID")["Name"].to_dict()

wide = values.pivot_table(index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")
wide_code = values.pivot_table(index="Language_ID", columns="Parameter_ID", values="Code_ID", aggfunc="first")
cov = wide.notna().sum(axis=0)
feats = cov[cov >= 300].index.tolist()
sub = wide[feats]
fill = sub.notna().mean(axis=1)
keep = set(fill[fill >= 0.5].index) | {l for l in LM if l in sub.index}  # ランドマークは必ず残す
sub = sub.loc[sorted(keep)]
sub_imp = sub.apply(lambda c: c.fillna(c.mode().iloc[0]))
cat = sub_imp.astype("category").apply(lambda c: c.cat.codes)
D = squareform(pdist(cat.values, metric="hamming"))
onehot = pd.get_dummies(sub_imp.astype(str)).astype(float).values
present = [l for l in LM if l in sub.index]
print(f"行列 {sub.shape}, 含まれるランドマーク {len(present)}/{len(LM)}")

meta = langs.set_index("ID").loc[sub.index]
macro = meta["Macroarea"].fillna("?").values
fam   = meta["Family"].fillna("?").values

# ランドマークの語順(81A)ラベル
WO_ORDER = ["SOV", "SVO", "VSO", "VOS", "OVS", "OSV", "No dominant order"]
WO_COL = dict(zip(WO_ORDER, plt.cm.tab10(np.linspace(0, 1, len(WO_ORDER)))))
def wo(lid):
    c = wide_code.loc[lid, "81A"] if "81A" in wide_code.columns else None
    return code_label.get(c, "?") if pd.notna(c) else "?"
lm_wo = {l: wo(l) for l in present}

# 埋め込み
emb = {
    "PCA": PCA(n_components=2, random_state=0).fit_transform(onehot - onehot.mean(0)),
    "t-SNE": TSNE(n_components=2, metric="precomputed", init="random",
                  perplexity=30, random_state=0).fit_transform(D),
    "UMAP": umap.UMAP(n_components=2, metric="precomputed", n_neighbors=15,
                      min_dist=0.1, random_state=0).fit_transform(D),
}
idx_of = {l: sub.index.get_loc(l) for l in present}


def overlay_landmarks(ax, E):
    seen = set()
    for l in present:
        x, y = E[idx_of[l]]
        w = lm_wo[l]
        lbl = w if w not in seen else None
        seen.add(w)
        ax.scatter([x], [y], s=240, marker="*", color=WO_COL.get(w, "gray"),
                   edgecolor="black", linewidth=1.2, zorder=5, label=lbl)
        ax.annotate(LM[l], (x, y), fontsize=10, fontweight="bold",
                    xytext=(6, 5), textcoords="offset points", zorder=6)


# ============================== ml_5 作り直し: 3手法 + ランドマーク(語順色)
fig, axes = plt.subplots(1, 3, figsize=(22, 7.5))
for ax, m in zip(axes, ["PCA", "t-SNE", "UMAP"]):
    E = emb[m]
    ax.scatter(E[:, 0], E[:, 1], s=8, alpha=.18, color="gray")
    overlay_landmarks(ax, E)
    ax.set_title(f"{m}", fontsize=13)
axes[0].legend(fontsize=9, markerscale=1.1, title="ランドマークの語順(81A)", loc="best")
fig.suptitle("ml_5｜次元圧縮3手法×ランドマーク（星=語順で色分け）: SOV系が血筋を超えて寄るか", fontsize=14)
fig.tight_layout()
fig.savefig("figures/ml_5_umap_tsne.png", dpi=120, bbox_inches="tight")
plt.close(fig); print("saved: ml_5")

# ============================== ml_6 作り直し: 教師なし vs 教師ありUMAP
fam_codes = pd.factorize(fam)[0]
E_unsup = emb["UMAP"]
E_sup = umap.UMAP(n_components=2, metric="precomputed", n_neighbors=15, min_dist=0.1,
                  random_state=0, target_metric="categorical").fit_transform(D, y=fam_codes)
sup_idx = {l: sub.index.get_loc(l) for l in present}
fig, axes = plt.subplots(1, 2, figsize=(17, 8))
for ax, E, t in [(axes[0], E_unsup, "教師なしUMAP（純粋な文法的類似）"),
                 (axes[1], E_sup, "教師ありUMAP（語族で整理＝血筋A軸）")]:
    ax.scatter(E[:, 0], E[:, 1], s=8, alpha=.18, color="gray")
    overlay_landmarks(ax, E)
    ax.set_title(t, fontsize=12)
axes[0].legend(fontsize=9, markerscale=1.1, title="語順(81A)")
fig.suptitle("ml_6｜教師なし vs 教師ありUMAP × ランドマーク", fontsize=14)
fig.tight_layout()
fig.savefig("figures/ml_6_supervised_umap.png", dpi=120, bbox_inches="tight")
plt.close(fig); print("saved: ml_6")

# ============================== ml_8 作り直し: 大きなUMAP + 距離ヒートマップ
fig = plt.figure(figsize=(20, 9))
ax1 = fig.add_subplot(1, 2, 1)
ax1.scatter(E_unsup[:, 0], E_unsup[:, 1], s=9, alpha=.15, color="gray")
overlay_landmarks(ax1, E_unsup)
ax1.legend(fontsize=9, markerscale=1.1, title="語順(81A)")
ax1.set_title("ランドマーク地図（教師なしUMAP, 88特徴）", fontsize=12)

ax2 = fig.add_subplot(1, 2, 2)
sm = pd.DataFrame(D, index=sub.index, columns=sub.index).loc[present, present] * 100
# 語順→言語名でソートして型のまとまりを見せる
order_l = sorted(present, key=lambda l: (WO_ORDER.index(lm_wo[l]) if lm_wo[l] in WO_ORDER else 9, LM[l]))
sm = sm.loc[order_l, order_l]
disp = [f"{LM[l]}({lm_wo[l]})" for l in order_l]
im = ax2.imshow(sm.values, cmap="viridis_r")
ax2.set_xticks(range(len(order_l))); ax2.set_xticklabels(disp, rotation=90, fontsize=8)
ax2.set_yticks(range(len(order_l))); ax2.set_yticklabels(disp, fontsize=8)
for i in range(len(order_l)):
    for j in range(len(order_l)):
        ax2.text(j, i, int(sm.values[i, j]), ha="center", va="center",
                 fontsize=6, color="white" if sm.values[i, j] > 45 else "black")
ax2.set_title("ランドマーク間の文法的距離(%不一致)\n語順順に整列＝同型の塊が見える", fontsize=12)
fig.colorbar(im, ax=ax2, fraction=.046, label="%不一致")
fig.suptitle("ml_8｜ランドマークで読む類型空間", fontsize=15)
fig.tight_layout()
fig.savefig("figures/ml_8_landmarks.png", dpi=120, bbox_inches="tight")
plt.close(fig); print("saved: ml_8")

# ============================== ml_9: 欧州SVO密集部の拡大サブ図
# UMAPでは座標がほぼ重なるので、この部分集合だけで距離を取り直しMDSで再配置する
from sklearn.manifold import MDS
EU = ["eng", "ger", "fre", "spa", "por", "rom", "grk", "rus", "ukr", "pol"]
EU = [l for l in EU if l in sub.index]
genus = langs.set_index("ID").loc[sub.index, "Genus"].fillna("?")
GEN_COL = {"Germanic": "#1f77b4", "Romance": "#d62728", "Slavic": "#2ca02c",
           "Greek": "#9467bd"}
eu_gen = {l: genus.loc[l] for l in EU}

# 部分距離行列（88特徴のHamming, %）
Dfull = pd.DataFrame(D, index=sub.index, columns=sub.index)
sub_d = Dfull.loc[EU, EU].values

mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8)
P = mds.fit_transform(sub_d)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
ax = axes[0]
for l, (x, y) in zip(EU, P):
    g = eu_gen[l]
    ax.scatter([x], [y], s=300, marker="o", color=GEN_COL.get(g, "gray"),
               edgecolor="black", linewidth=1.2, zorder=4)
    ax.annotate(f"{LM[l]}", (x, y), fontsize=12, fontweight="bold",
                xytext=(8, 6), textcoords="offset points", zorder=5)
# genus 凡例
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                  markeredgecolor="black", markersize=12, label=g)
           for g, c in GEN_COL.items() if g in eu_gen.values()]
ax.legend(handles=handles, fontsize=11, title="genus（小語族）")
ax.set_title("(a) 欧州SVO語だけで再配置(MDS)\n点=色はgenus。密集部の内部構造を分離", fontsize=12)

ax = axes[1]
order_eu = sorted(EU, key=lambda l: (eu_gen[l], LM[l]))
hm = Dfull.loc[order_eu, order_eu].values * 100
disp = [f"{LM[l]}［{eu_gen[l]}］" for l in order_eu]
im = ax.imshow(hm, cmap="viridis_r", vmin=0, vmax=hm.max())
ax.set_xticks(range(len(order_eu))); ax.set_xticklabels(disp, rotation=90, fontsize=9)
ax.set_yticks(range(len(order_eu))); ax.set_yticklabels(disp, fontsize=9)
for i in range(len(order_eu)):
    for j in range(len(order_eu)):
        ax.text(j, i, int(hm[i, j]), ha="center", va="center", fontsize=8,
                color="white" if hm[i, j] > hm.max() * 0.6 else "black")
ax.set_title("(b) 欧州SVO語の相互距離(%不一致)\ngenus順に整列", fontsize=12)
fig.colorbar(im, ax=ax, fraction=.046, label="%不一致")
fig.suptitle("ml_9｜欧州SVO語（標準ヨーロッパ語圏）の拡大", fontsize=15)
fig.tight_layout()
fig.savefig("figures/ml_9_european_zoom.png", dpi=120, bbox_inches="tight")
plt.close(fig); print("saved: ml_9")
