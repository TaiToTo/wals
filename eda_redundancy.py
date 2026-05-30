"""2) リーク/冗長: 全特徴ペアの Cramér's V を総当たりし、冗長クラスタを洗い出す。"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

values = pd.read_csv("cldf/values.csv", low_memory=False)
params = pd.read_csv("cldf/parameters.csv")
pn = params.set_index("ID")["Name"]
wide = values.pivot_table(index="Language_ID", columns="Parameter_ID",
                          values="Value", aggfunc="first")
cov = wide.notna().sum(axis=0)
feats = cov[cov >= 100].index.tolist()
W = wide[feats]
print(f"対象特徴: {len(feats)}  全ペア: {len(feats)*(len(feats)-1)//2:,}")

# 各特徴を整数コード化（NaN=-1）
codes = {f: pd.factorize(W[f], use_na_sentinel=True)[0] for f in feats}
arr = {f: np.asarray(codes[f]) for f in feats}

MIN_OVERLAP = 50
def cv_pair(a, b):
    m = (a >= 0) & (b >= 0)
    if m.sum() < MIN_OVERLAP:
        return np.nan, int(m.sum())
    aa = pd.factorize(a[m])[0]; bb = pd.factorize(b[m])[0]
    na, nb = aa.max()+1, bb.max()+1
    if na < 2 or nb < 2:
        return np.nan, int(m.sum())
    t = np.zeros((na, nb)); np.add.at(t, (aa, bb), 1)
    n = t.sum(); exp = np.outer(t.sum(1), t.sum(0))/n
    chi2 = (((t-exp)**2)/exp).sum()
    return float(np.sqrt((chi2/n)/(min(na, nb)-1))), int(m.sum())

n = len(feats)
M = np.full((n, n), np.nan)
pairs = []
for i in range(n):
    M[i, i] = 1.0
    ai = arr[feats[i]]
    for j in range(i+1, n):
        v, ov = cv_pair(ai, arr[feats[j]])
        M[i, j] = M[j, i] = v
        if not np.isnan(v):
            pairs.append((feats[i], feats[j], v, ov))
pdf = pd.DataFrame(pairs, columns=["a", "b", "V", "overlap"])
print("計算完了")

# ---- 冗長ペアの集計 ----
for thr in [0.7, 0.8, 0.9]:
    print(f"  V>={thr}: {(pdf.V>=thr).sum():>4} ペア")
print("\n=== 最も冗長な特徴ペア Top15 (リーク候補) ===")
for _, r in pdf.sort_values("V", ascending=False).head(15).iterrows():
    print(f"   V={r.V:.2f} ov={r.overlap:4d}  {r.a:5s}×{r.b:5s}  "
          f"{pn.get(r.a,'')[:24]} | {pn.get(r.b,'')[:24]}")

# ---- 図: 全ペアVのヒストグラム + 高冗長特徴のヒートマップ ----
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
axes[0].hist(pdf.V.dropna(), bins=40, color="#55A868", edgecolor="white")
for thr in [0.7, 0.8, 0.9]:
    axes[0].axvline(thr, ls="--", color="crimson", alpha=.6)
axes[0].set(xlabel="Cramér's V（特徴ペア）", ylabel="ペア数",
            title=f"2a. 全{len(pdf):,}ペアの連関分布\n(破線=0.7/0.8/0.9)")

# 高冗長に絡む特徴だけ抽出してヒートマップ
hot = sorted(set(pdf[pdf.V >= 0.8].a) | set(pdf[pdf.V >= 0.8].b))
idx = [feats.index(f) for f in hot]
sub = M[np.ix_(idx, idx)]
im = axes[1].imshow(sub, cmap="magma", vmin=0, vmax=1)
axes[1].set_xticks(range(len(hot))); axes[1].set_xticklabels(hot, rotation=90, fontsize=6)
axes[1].set_yticks(range(len(hot))); axes[1].set_yticklabels(hot, fontsize=6)
axes[1].set_title(f"2b. 高冗長(V>=0.8)に絡む{len(hot)}特徴の連関")
fig.colorbar(im, ax=axes[1], label="Cramér's V", fraction=.046)
fig.suptitle("リーク/冗長スキャン: 強相関ペアは片方を落とすか派生関係を確認", fontsize=13)
fig.tight_layout()
fig.savefig("figures/ml_2_redundancy.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_2_redundancy.png")
print("DONE part2")
