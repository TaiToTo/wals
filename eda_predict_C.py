"""Cの検証: 含意的普遍性が血筋(A)を超えて成立するかを予測タスクで確認。
ランダムCV vs 語族GroupKFold vs 多数決ベースライン。"""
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
codes  = pd.read_csv("cldf/codes.csv")
cl = codes.set_index("ID")["Name"].to_dict()
wc = values.pivot_table(index="Language_ID", columns="Parameter_ID",
                        values="Code_ID", aggfunc="first")
fam_all = langs.set_index("ID")["Family"]

# 予測子に使う語順系特徴（atomic, 合成81Aは除外）。Aの証拠(代名詞/屈折)は元々含まない。
PREDICTORS = ["82A", "83A", "85A", "86A", "87A", "88A", "89A", "90A",
              "93A", "94A", "95A", "96A", "97A", "143A", "144A"]
# 各対象の二値化（上位2クラス）
TARGETS = {
    "85A": ("前後置詞", ["Postpositions", "Prepositions"]),
    "86A": ("属格-名詞順", ["Genitive-Noun", "Noun-Genitive"]),
    "87A": ("形容詞-名詞順", ["Adjective-Noun", "Noun-Adjective"]),
    "83A": ("目的語-動詞順", ["OV", "VO"]),
}


def evaluate(target):
    # 対象を持ち、二値クラスに入る言語
    tgt_lab = wc[target].map(cl)
    keep_lab = TARGETS[target][1]
    mask = tgt_lab.isin(keep_lab)
    ids = tgt_lab[mask].index
    ids = [i for i in ids if pd.notna(fam_all.get(i))]
    y = tgt_lab.loc[ids].values
    fam = fam_all.loc[ids].values

    preds = [p for p in PREDICTORS if p != target]
    Xcat = wc.loc[ids, preds].map(lambda c: cl.get(c, np.nan))
    Xcat = Xcat.apply(lambda c: c.fillna(c.mode().iloc[0] if not c.mode().empty else "NA"))
    X = pd.get_dummies(Xcat.astype(str)).astype(float).values

    lr = LogisticRegression(max_iter=2000)
    maj = DummyClassifier(strategy="most_frequent")
    base = cross_val_score(maj, X, y, cv=5).mean()
    rand = cross_val_score(lr, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    grp  = cross_val_score(lr, X, y, cv=GroupKFold(5), groups=fam).mean()
    return dict(target=target, n=len(y), nfam=len(set(fam)),
                majority=base, random_cv=rand, family_cv=grp,
                ids=ids, y=y, X=X, preds=preds, Xcat=Xcat)


results = {}
print(f"{'対象':14} {'n':>5} {'語族':>5} | {'多数決':>7} {'ランダムCV':>9} {'語族CV':>7} | "
      f"{'C(族超)':>7} {'A(水増)':>7}")
for t in TARGETS:
    r = evaluate(t)
    results[t] = r
    c_gain = r["family_cv"] - r["majority"]      # 多数決を超える分=C
    a_infl = r["random_cv"] - r["family_cv"]     # ランダム-族CV=Aの水増し
    print(f"{t} {TARGETS[t][0]:9} {r['n']:5d} {r['nfam']:5d} | "
          f"{r['majority']*100:6.1f}% {r['random_cv']*100:8.1f}% {r['family_cv']*100:6.1f}% | "
          f"{c_gain*100:+6.1f}% {a_infl*100:+6.1f}%")

# ===== 図: 対象ごとに 多数決 / ランダムCV / 語族CV =====
fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
ax = axes[0]
labels = [f"{t}\n{TARGETS[t][0]}" for t in TARGETS]
x = np.arange(len(TARGETS)); w = 0.26
ax.bar(x - w, [results[t]["majority"]*100 for t in TARGETS], w, label="多数決ベースライン", color="#bbbbbb")
ax.bar(x,     [results[t]["random_cv"]*100 for t in TARGETS], w, label="ランダムCV(Aで水増し)", color="#dd8452")
ax.bar(x + w, [results[t]["family_cv"]*100 for t in TARGETS], w, label="語族GroupKFold(正直)", color="#4c72b0")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("予測精度 (%)"); ax.set_ylim(40, 100)
ax.set_title("含意的普遍性の予測精度\n語族CV>多数決 ⇒ Cは血筋を超えて成立")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3)

# headline: 83A(OV/VO) → 85A(前後置詞) の含意（全データの条件付き確率）
ov = wc["83A"].map(cl); ap = wc["85A"].map(cl)
d = pd.DataFrame({"OV_VO": ov, "adp": ap}).dropna()
d = d[d.OV_VO.isin(["OV", "VO"]) & d.adp.isin(["Postpositions", "Prepositions"])]
ct = pd.crosstab(d.OV_VO, d.adp, normalize="index") * 100
ax2 = axes[1]
ct.plot(kind="bar", ax=ax2, color=["#55a868", "#c44e52"], rot=0)
ax2.set_title("含意の実体: 83A(目的語-動詞) → 85A(前後置詞)\nOV⇒後置詞 / VO⇒前置詞")
ax2.set_ylabel("%"); ax2.set_xlabel("目的語と動詞の順")
for c in ax2.containers:
    ax2.bar_label(c, fmt="%.0f%%", fontsize=9)
ax2.legend(title="前後置詞", fontsize=9)
fig.suptitle("ml_11｜C(機能的普遍性)の検証 — 語族を統制しても成立するか", fontsize=14)
fig.tight_layout()
fig.savefig("figures/ml_11_universals_test.png", dpi=105, bbox_inches="tight")
plt.close(fig)
print("\nsaved: figures/ml_11_universals_test.png")

# 参考: 85AをOV/VO(83A)だけで予測した場合の語族CV
r = results["85A"]
only83 = pd.get_dummies(r["Xcat"][["83A"]].astype(str)).astype(float).values
acc = cross_val_score(LogisticRegression(max_iter=2000), only83, r["y"],
                      cv=GroupKFold(5), groups=fam_all.loc[r["ids"]].values).mean()
print(f"\n[参考] 85Aを『83A(OV/VO)だけ』で予測した語族CV精度: {acc*100:.1f}%  "
      f"(多数決 {r['majority']*100:.1f}%)")
