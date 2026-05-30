"""ML前の健全性EDA: 1)非独立性  2)リーク/冗長  3)クラス不均衡。"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

values = pd.read_csv("cldf/values.csv", low_memory=False)
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)
params = pd.read_csv("cldf/parameters.csv")
pn = params.set_index("ID")["Name"]

wide = values.pivot_table(index="Language_ID", columns="Parameter_ID",
                          values="Value", aggfunc="first")
present = wide.notna()
cov = present.sum(0)
# 信頼できる特徴に絞る（カバレッジ100言語以上）
feats = cov[cov >= 100].index.tolist()
print(f"対象特徴(cov>=100): {len(feats)} / {wide.shape[1]}")

meta = langs.set_index("ID")[["Family", "Genus", "Macroarea"]]
wide_m = wide.join(meta)


# ---- 高速 Cramér's V (整数エンコード済み配列) ----
def cramers_v(a, b):
    ca, _ = pd.factorize(a, use_na_sentinel=True)
    cb, _ = pd.factorize(b, use_na_sentinel=True)
    na, nb = ca.max() + 1, cb.max() + 1
    if na < 2 or nb < 2:
        return np.nan
    t = np.zeros((na, nb))
    np.add.at(t, (ca, cb), 1)
    n = t.sum()
    exp = np.outer(t.sum(1), t.sum(0)) / n
    chi2 = (((t - exp) ** 2) / exp).sum()
    return np.sqrt((chi2 / n) / (min(na, nb) - 1))


# ===================================================== 1) 非独立性
fam_sig, gen_sig, area_sig = {}, {}, {}
for f in feats:
    sub = wide_m[[f, "Family", "Genus", "Macroarea"]].dropna(subset=[f])
    fam_sig[f]  = cramers_v(sub[f], sub["Family"].fillna("?"))
    gen_sig[f]  = cramers_v(sub[f], sub["Genus"].fillna("?"))
    area_sig[f] = cramers_v(sub[f], sub["Macroarea"].fillna("?"))
sig = pd.DataFrame({"family": fam_sig, "genus": gen_sig, "area": area_sig})

print("\n=== 1) 非独立性: 系統/地理シグナル(Cramér's V) ===")
print(f"特徴あたり平均  family={sig.family.mean():.2f}  genus={sig.genus.mean():.2f}  area={sig.area.mean():.2f}")
print(f"実効サンプル数の目安: 言語={present.shape[0]}  語族={meta.Family.nunique()}  genus={meta.Genus.nunique()}")
print("\n系統シグナルが強い特徴 Top8 (語族でほぼ決まる=独立でない):")
for f, v in sig.genus.sort_values(ascending=False).head(8).items():
    print(f"   {f:6s} genus_V={v:.2f}  {pn.get(f,'')[:42]}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ax = axes[0]
ax.hist(sig.genus.dropna(), bins=25, alpha=.6, label=f"genus (平均{sig.genus.mean():.2f})", color="#C44E52")
ax.hist(sig.area.dropna(), bins=25, alpha=.6, label=f"macroarea (平均{sig.area.mean():.2f})", color="#4C72B0")
ax.set(xlabel="Cramér's V（特徴 vs 系統/地理）", ylabel="特徴数",
       title="1. 各特徴は系統・地理でどれだけ説明されるか")
ax.legend(); ax.grid(alpha=.3)
ax = axes[1]
ax.scatter(sig.area, sig.genus, s=18, alpha=.6)
lim = [0, max(sig.area.max(), sig.genus.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=.8)
ax.set(xlabel="地理シグナル (vs Macroarea)", ylabel="系統シグナル (vs Genus)",
       title="2. 系統 vs 地理（対角上=系統優位）", xlim=lim, ylim=lim)
ax.grid(alpha=.3)
fig.suptitle("非独立性: 言語は i.i.d. ではない → 語族単位の分割が必要", fontsize=13)
fig.tight_layout()
fig.savefig("figures/ml_1_nonindependence.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_1_nonindependence.png")


# ===================================================== 3) クラス不均衡
rows = []
for f in feats:
    vc = wide[f].dropna().value_counts(normalize=True)
    p = vc.values
    ent = -(p * np.log(p)).sum() / np.log(len(p)) if len(p) > 1 else 0.0
    rows.append({"feat": f, "ncat": len(p), "top_share": p.max(),
                 "norm_entropy": ent, "cov": int(cov[f])})
imb = pd.DataFrame(rows).set_index("feat")
print("\n=== 3) クラス不均衡 ===")
print(f"最頻クラス>90%の準定数特徴: {(imb.top_share>0.9).sum()} 個")
print("ほぼ無情報(最頻>90%) Top6:")
for f, r in imb.sort_values("top_share", ascending=False).head(6).iterrows():
    print(f"   {f:6s} 最頻{r.top_share*100:.0f}%  cat={int(r.ncat)}  {pn.get(f,'')[:40]}")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].hist(imb.top_share, bins=25, color="#8172B3", edgecolor="white")
axes[0].axvline(.9, color="crimson", ls="--", label="90%閾値")
axes[0].set(xlabel="最頻クラスの比率", ylabel="特徴数",
            title="3a. クラス不均衡（右ほど無情報）"); axes[0].legend()
sc = axes[1].scatter(imb.ncat, imb.norm_entropy, c=imb.top_share,
                     cmap="viridis_r", s=25)
axes[1].set(xlabel="カテゴリ数", ylabel="正規化エントロピー(1=均等)",
            title="3b. カテゴリ数 × 均等さ")
fig.colorbar(sc, ax=axes[1], label="最頻クラス比率")
fig.suptitle("クラス不均衡: 準定数特徴は除外候補・稀少カテゴリは層化を壊す", fontsize=13)
fig.tight_layout()
fig.savefig("figures/ml_3_imbalance.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_3_imbalance.png")

# 後段(リーク/冗長)で使うため保存
sig.to_csv("figures/_sig.csv"); imb.to_csv("figures/_imb.csv")
print("\nDONE part1 (1 & 3)")
