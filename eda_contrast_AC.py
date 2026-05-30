"""A/C対照実験: 系統依存(A)の特徴と機能的普遍(C)の特徴で予測の振る舞いを比較。
C型 → 語族CVが多数決を大きく上回る・A水増しほぼ0。
A型 → 語族CVは多数決並み・ランダムCVだけ高い(=Aの水増し)。"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, KFold, GroupKFold
from sklearn.dummy import DummyClassifier

values = pd.read_csv("cldf/values.csv", low_memory=False)
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)
cl = pd.read_csv("cldf/codes.csv").set_index("ID")["Name"].to_dict()
pn = pd.read_csv("cldf/parameters.csv").set_index("ID")["Name"].to_dict()
wc = values.pivot_table(index="Language_ID", columns="Parameter_ID", values="Code_ID", aggfunc="first")
wl = wc.apply(lambda col: col.map(lambda c: cl.get(c, np.nan)))   # ラベル化
fam_all = langs.set_index("ID")["Family"]

cov = wc.notna().sum(axis=0)
POOL0 = cov[cov >= 300].index.tolist()


def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.size == 0 or t.values.sum() == 0:
        return 0.0
    n = t.values.sum(); exp = np.outer(t.sum(1), t.sum(0)) / n
    chi2 = (((t - exp) ** 2) / exp).values.sum()
    r, c = t.shape
    return np.sqrt((chi2 / n) / (min(r, c) - 1)) if min(r, c) > 1 else 0.0


TYPE = {  # target: (種別, 表示名, 上位nクラス)
    "85A": ("C", "前後置詞", 2), "87A": ("C", "形容詞-名詞", 2),
    "39A": ("A", "包括/除外(代名詞)", 2), "136B": ("A", "1人称のM音", 2),
    "129A": ("A", "手と腕(語彙)", 2), "26A": ("A?", "接辞型", 2),
}


def evaluate(target, ncls):
    lab = wl[target]
    keep = lab.value_counts().head(ncls).index
    ids = [i for i in lab[lab.isin(keep)].index if pd.notna(fam_all.get(i))]
    y = lab.loc[ids].values
    fam = fam_all.loc[ids].values
    # 予測子: プールから target と 高V(定義重複B) を除去
    preds = []
    for p in POOL0:
        if p == target:
            continue
        s = wl.loc[ids, [target, p]].dropna()
        if len(s) > 40 and cramers_v(s[target], s[p]) > 0.75:
            continue   # B(定義重複)を除外
        preds.append(p)
    Xc = wl.loc[ids, preds].apply(lambda c: c.fillna(c.mode().iloc[0] if not c.mode().empty else "NA"))
    X = pd.get_dummies(Xc.astype(str)).astype(float).values
    lr = LogisticRegression(max_iter=2000)
    maj = cross_val_score(DummyClassifier(strategy="most_frequent"), X, y, cv=5).mean()
    rand = cross_val_score(lr, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    grp = cross_val_score(lr, X, y, cv=GroupKFold(5), groups=fam).mean()
    return dict(n=len(y), nfam=len(set(fam)), majority=maj, random_cv=rand, family_cv=grp)


order = ["85A", "87A", "39A", "136B", "129A", "26A"]
res = {}
print(f"{'対象':18}{'型':4}{'n':>5}{'族':>5} | {'多数決':>6}{'ランダム':>7}{'語族CV':>6} | {'C(族超)':>7}{'A(水増)':>7}")
for t in order:
    r = evaluate(t, TYPE[t][2]); res[t] = r
    c = r["family_cv"] - r["majority"]; a = r["random_cv"] - r["family_cv"]
    print(f"{t} {TYPE[t][1]:11}{TYPE[t][0]:4}{r['n']:5d}{r['nfam']:5d} | "
          f"{r['majority']*100:5.0f}%{r['random_cv']*100:6.0f}%{r['family_cv']*100:5.0f}% | "
          f"{c*100:+6.1f}%{a*100:+6.1f}%")

# ===== 図 =====
fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
ax = axes[0]
x = np.arange(len(order)); w = 0.26
ax.bar(x - w, [res[t]["majority"]*100 for t in order], w, label="多数決", color="#bbbbbb")
ax.bar(x,     [res[t]["random_cv"]*100 for t in order], w, label="ランダムCV", color="#dd8452")
ax.bar(x + w, [res[t]["family_cv"]*100 for t in order], w, label="語族GroupKFold", color="#4c72b0")
ax.set_xticks(x)
ax.set_xticklabels([f"{t}\n{TYPE[t][1]}\n[{TYPE[t][0]}]" for t in order], fontsize=8)
ax.axvspan(-0.5, 1.5, color="#4c72b0", alpha=.06)
ax.axvspan(1.5, 5.5, color="#dd8452", alpha=.06)
ax.text(0.5, 99, "C型(機能的)", ha="center", fontsize=11, color="#26456e")
ax.text(3.5, 99, "A型(系統依存)", ha="center", fontsize=11, color="#8a4a26")
ax.set_ylabel("予測精度(%)"); ax.set_ylim(40, 102); ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)
ax.set_title("予測精度の比較")

ax = axes[1]
cg = [(res[t]["family_cv"]-res[t]["majority"])*100 for t in order]
ai = [(res[t]["random_cv"]-res[t]["family_cv"])*100 for t in order]
ax.bar(x - 0.2, cg, 0.4, label="C(族超え)=語族CV−多数決", color="#4c72b0")
ax.bar(x + 0.2, ai, 0.4, label="A(水増し)=ランダム−語族CV", color="#dd8452")
ax.axhline(0, color="k", lw=.6)
ax.set_xticks(x); ax.set_xticklabels([f"{t}\n[{TYPE[t][0]}]" for t in order], fontsize=8)
ax.set_ylabel("精度差(%ポイント)"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)
ax.set_title("C成分 と A成分 の分離\nC型は青が大/橙小、A型は青が小/橙大")
fig.suptitle("ml_12｜A/C対照実験 — 機能的普遍(C)と系統依存(A)は別レイヤー", fontsize=14)
fig.tight_layout()
fig.savefig("figures/ml_12_contrast_AC.png", dpi=105, bbox_inches="tight")
plt.close(fig)
print("\nsaved: figures/ml_12_contrast_AC.png")
