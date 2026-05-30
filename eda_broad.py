"""
WALS 広く浅く EDA — 11領域すべてをカバー。
figures/broad_*.png を出力する。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 日本語フォント（macOS）。文字化け(□)防止。
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = "figures"
os.makedirs(FIG, exist_ok=True)

values = pd.read_csv("cldf/values.csv", low_memory=False)
codes  = pd.read_csv("cldf/codes.csv")
params = pd.read_csv("cldf/parameters.csv", dtype={"Chapter_ID": str})
chap   = pd.read_csv("cldf/chapters.csv", dtype={"ID": str, "Area_ID": str})
areas  = pd.read_csv("cldf/areas.csv", dtype={"ID": str})
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)

ar = areas.set_index("ID")["Name"]
ch = chap.set_index("ID")["Area_ID"]
params["Area"] = params["Chapter_ID"].map(ch).map(ar)
pn = params.set_index("ID")["Name"]


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved:", p)


def labelled(pid):
    cl = codes[codes.Parameter_ID == pid].set_index("ID")["Name"]
    v = values[values.Parameter_ID == pid].copy()
    v["lab"] = v["Code_ID"].map(cl)
    return v.dropna(subset=["lab"])


# 各領域の代表特徴（カバレッジ＋話題性で選定）
REP = [
    ("Phonology",          "13A", "Tone（声調）"),
    ("Morphology",         "26A", "Prefix vs Suffix（接辞の位置）"),
    ("Nominal Categories", "33A", "Coding of Nominal Plurality（複数表示）"),
    ("Nominal Syntax",     "38A", "Indefinite Articles（不定冠詞）"),
    ("Verbal Categories",  "69A", "Position of Tense-Aspect Affixes（時制相接辞）"),
    ("Word Order",         "81A", "Order of S, O and V（語順）"),
    ("Simple Clauses",     "100A","Alignment of Verbal Person Marking（格配列）"),
    ("Complex Sentences",  "124A","'Want' Complement Subjects（願望補文）"),
    ("Lexicon",            "129A","Hand and Arm（手と腕）"),
    ("Sign Languages",     "140A","Question Particles in SL（手話疑問詞）"),
    ("Other",              "142A","Para-Linguistic Clicks（クリック音）"),
]

# ============================================ 図A: 領域ごとのデータ網羅性
nfeat = params.groupby("Area").size().reindex(ar.tolist())
nval  = values.merge(params[["ID", "Area"]], left_on="Parameter_ID",
                     right_on="ID").groupby("Area").size().reindex(ar.tolist())
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].barh(range(len(nfeat)), nfeat.values, color="#4C72B0")
axes[0].set_yticks(range(len(nfeat))); axes[0].set_yticklabels(nfeat.index, fontsize=9)
axes[0].invert_yaxis(); axes[0].set_title("領域ごとの特徴数 (計192)")
for i, v in enumerate(nfeat.values):
    axes[0].text(v + 0.5, i, str(int(v)), va="center", fontsize=8)
axes[1].barh(range(len(nval)), nval.values, color="#55A868")
axes[1].set_yticks(range(len(nval))); axes[1].set_yticklabels(nval.index, fontsize=9)
axes[1].invert_yaxis(); axes[1].set_title("領域ごとの値(観測)の総数")
for i, v in enumerate(nval.values):
    axes[1].text(v + 100, i, f"{int(v):,}", va="center", fontsize=8)
fig.suptitle("A. 11領域のデータ量（語順だけでなく音韻〜語彙〜手話まで）", fontsize=13)
save(fig, "broad_A_area_coverage.png")

# ============================================ 図B: 各領域の代表特徴の分布（11パネル）
fig, axes = plt.subplots(4, 3, figsize=(17, 18))
axes = axes.ravel()
for k, (area, pid, jp) in enumerate(REP):
    ax = axes[k]
    v = labelled(pid)
    d = v["lab"].value_counts().head(8)
    colors = plt.cm.tab20(np.linspace(0, 1, len(d)))
    ax.barh(range(len(d)), d.values, color=colors)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([s[:24] for s in d.index], fontsize=8)
    ax.invert_yaxis()
    ax.set_title(f"[{area}] {pid}\n{jp}  (n={len(v)})", fontsize=9)
    for i, val in enumerate(d.values):
        ax.text(val, i, f" {val} ({val/len(v)*100:.0f}%)", va="center", fontsize=7)
# 余ったパネルを消す
for k in range(len(REP), len(axes)):
    axes[k].axis("off")
fig.suptitle("B. 各領域の代表特徴の分布（広く浅く）", fontsize=15, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.99])
save(fig, "broad_B_feature_distributions.png")

# ============================================ 図C: 領域横断の相関（Cramér's V）
def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.size == 0 or t.values.sum() == 0:
        return np.nan
    exp = np.outer(t.sum(1), t.sum(0)) / t.values.sum()
    chi2 = (((t - exp) ** 2) / exp).values.sum()
    n = t.values.sum()
    r, c = t.shape
    return np.sqrt((chi2 / n) / (min(r - 1, c - 1) or 1))

pids = [pid for _, pid, _ in REP]
wide = values[values.Parameter_ID.isin(pids)].pivot_table(
    index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")
M = np.full((len(pids), len(pids)), np.nan)
for i, p in enumerate(pids):
    for j, q in enumerate(pids):
        if p == q:
            M[i, j] = 1.0; continue
        if p not in wide or q not in wide:
            continue
        sub = wide[[p, q]].dropna()
        if len(sub) > 25:
            M[i, j] = cramers_v(sub[p], sub[q])
jp_map = {pid: jp for _, pid, jp in REP}
tick_labels = [f"{pid}: {jp_map[pid]}" for pid in pids]
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(M, cmap="magma", vmin=0, vmax=1)
ax.set_xticks(range(len(pids)))
ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(pids)))
ax.set_yticklabels(tick_labels, fontsize=8)
for i in range(len(pids)):
    for j in range(len(pids)):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.55 else "black", fontsize=8)
ax.set_title("C. 領域横断の特徴間連関 (Cramér's V)\n各領域1代表特徴", fontsize=12)
fig.colorbar(im, ax=ax, label="Cramér's V")
save(fig, "broad_C_cross_area_association.png")

print("\nDONE")
