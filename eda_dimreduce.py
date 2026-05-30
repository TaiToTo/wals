"""次元圧縮(MCA≒one-hot+PCA)とクラスタリング。
構造が語族(A)・地理を再現するかを可視化・定量化する。"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

values = pd.read_csv("cldf/values.csv", low_memory=False)
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)
wide = values.pivot_table(index="Language_ID", columns="Parameter_ID",
                          values="Value", aggfunc="first")
cov = wide.notna().sum(axis=0)
feats = cov[cov >= 300].index.tolist()          # 88特徴 / 8領域
sub = wide[feats]

# 言語側: これら88特徴のうち50%以上埋まっている言語に限定
fill = sub.notna().mean(axis=1)
keep = fill[fill >= 0.5].index
sub = sub.loc[keep]
print(f"分析行列: {sub.shape[0]} 言語 × {sub.shape[1]} 特徴  "
      f"(残存欠損率 {sub.isna().mean().mean()*100:.0f}%)")

# 残りの欠損は各特徴の最頻値で軽く補完（密な言語に限定済み）
sub_imp = sub.apply(lambda c: c.fillna(c.mode().iloc[0]))

# one-hot（=MCAの指示行列）
X = pd.get_dummies(sub_imp.astype(str), prefix_sep="=").astype(float).values
X = X - X.mean(axis=0)                            # 中心化
print(f"one-hot次元: {X.shape[1]}")

pca = PCA(n_components=10, random_state=0)
Z = pca.fit_transform(X)
evr = pca.explained_variance_ratio_
print(f"寄与率: PC1={evr[0]*100:.1f}% PC2={evr[1]*100:.1f}% 累積(10)={evr[:10].sum()*100:.1f}%")

meta = langs.set_index("ID").loc[sub.index]
macro = meta["Macroarea"].fillna("?")
fam   = meta["Family"].fillna("?")

# クラスタリング（語族数オーダーに合わせ過ぎないよう k=12）
K = 12
km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(Z)
cl = km.labels_
ari_fam = adjusted_rand_score(fam, cl)
ari_mac = adjusted_rand_score(macro, cl)
nmi_fam = normalized_mutual_info_score(fam, cl)
nmi_mac = normalized_mutual_info_score(macro, cl)
print(f"\nクラスタ(k={K}) と外部ラベルの一致:")
print(f"  vs 語族  ARI={ari_fam:.2f}  NMI={nmi_fam:.2f}")
print(f"  vs 地理  ARI={ari_mac:.2f}  NMI={nmi_mac:.2f}")

# ===== 図 =====
fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
# (a) 地理で色分け
for a, idx in macro.groupby(macro).groups.items():
    p = sub.index.get_indexer(idx)
    axes[0].scatter(Z[p, 0], Z[p, 1], s=10, alpha=.6, label=a)
axes[0].set(title=f"(a) PC1-PC2 / 地理で色分け\nPC1={evr[0]*100:.0f}% PC2={evr[1]*100:.0f}%",
            xlabel="PC1", ylabel="PC2"); axes[0].legend(fontsize=7, markerscale=2)
# (b) 主要語族で色分け
top_fams = fam.value_counts().head(8).index
for f in top_fams:
    p = sub.index.get_indexer(fam[fam == f].index)
    axes[1].scatter(Z[p, 0], Z[p, 1], s=12, alpha=.7, label=f)
other = fam[~fam.isin(top_fams)].index
p = sub.index.get_indexer(other)
axes[1].scatter(Z[p, 0], Z[p, 1], s=6, alpha=.15, color="gray", label="その他")
axes[1].set(title="(b) PC1-PC2 / 主要語族で色分け", xlabel="PC1", ylabel="PC2")
axes[1].legend(fontsize=7, markerscale=2)
# (c) クラスタ×語族の一致ヒートマップ（主要語族のみ）
ct = pd.crosstab(cl, fam)[top_fams]
im = axes[2].imshow(ct.values, cmap="magma", aspect="auto")
axes[2].set_xticks(range(len(top_fams)))
axes[2].set_xticklabels(top_fams, rotation=45, ha="right", fontsize=8)
axes[2].set_yticks(range(K)); axes[2].set_yticklabels([f"C{i}" for i in range(K)], fontsize=8)
axes[2].set(title=f"(c) クラスタ×語族\nARI(語族)={ari_fam:.2f}  ARI(地理)={ari_mac:.2f}",
            xlabel="主要語族", ylabel="クラスタ")
fig.colorbar(im, ax=axes[2], label="言語数", fraction=.046)
fig.suptitle("次元圧縮＋クラスタリング: 教師なし構造は何を再現するか", fontsize=14)
fig.tight_layout()
fig.savefig("figures/ml_4_dimreduce.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_4_dimreduce.png")
