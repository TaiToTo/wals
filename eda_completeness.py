"""欠損なしサンプルの分析: 完全ケース数と、特徴選択のトレードオフ。"""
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
present = wide.notna()
nL, nP = present.shape

# ---- 戦略1: カバレッジ順 ----
cov = present.sum(axis=0).sort_values(ascending=False)
cov_order = cov.index.tolist()
ks = list(range(1, 61))
cov_comp = [int(present[cov_order[:k]].all(axis=1).sum()) for k in ks]

# ---- 戦略2: 貪欲法（完全ケース言語を最大化） ----
P = present.values
colnames = present.columns.tolist()
# 初手はカバレッジ最大の列
chosen = [colnames.index(cov_order[0])]
mask = P[:, chosen[0]].copy()              # 現在の完全ケース言語(bool)
greedy_comp = [int(mask.sum())]
remaining = set(range(nP)) - set(chosen)
GREEDY_MAX = 60
while len(chosen) < GREEDY_MAX and remaining:
    best_c, best_keep = None, -1
    for c in remaining:
        keep = int((mask & P[:, c]).sum())   # この列を足したときに残る言語数
        if keep > best_keep:
            best_keep, best_c = keep, c
    chosen.append(best_c)
    mask = mask & P[:, best_c]
    greedy_comp.append(int(mask.sum()))
    remaining.discard(best_c)

greedy_ks = list(range(1, len(greedy_comp) + 1))

# ---- 図1: トレードオフ曲線 ----
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
ax = axes[0]
ax.plot(ks, cov_comp, "-o", ms=3, label="カバレッジ順に選択")
ax.plot(greedy_ks, greedy_comp, "-s", ms=3, label="貪欲法(完全ケース最大化)")
ax.set(xlabel="選んだ特徴数 k", ylabel="k特徴すべてを持つ言語数",
       title="特徴数 vs 完全ケース言語数")
ax.legend(); ax.grid(alpha=.3)

ax = axes[1]
cov_area = [k * c for k, c in zip(ks, cov_comp)]
greedy_area = [k * c for k, c in zip(greedy_ks, greedy_comp)]
ax.plot(ks, cov_area, "-o", ms=3, label="カバレッジ順")
ax.plot(greedy_ks, greedy_area, "-s", ms=3, label="貪欲法")
ax.set(xlabel="選んだ特徴数 k", ylabel="完全な部分表のセル数 (k × 言語数)",
       title="欠損ゼロ部分表の大きさ")
ax.legend(); ax.grid(alpha=.3)
gi = int(np.argmax(greedy_area))
ax.annotate(f"最大: k={greedy_ks[gi]}, {greedy_comp[gi]}言語\n={greedy_area[gi]:,}セル",
            xy=(greedy_ks[gi], greedy_area[gi]),
            xytext=(greedy_ks[gi]+5, greedy_area[gi]*0.8),
            arrowprops=dict(arrowstyle="->"))
fig.suptitle("欠損ゼロを保ちつつ使える特徴／言語のトレードオフ", fontsize=13)
fig.tight_layout()
fig.savefig("figures/comp_tradeoff.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("saved: figures/comp_tradeoff.png")

# ---- 代表的な k での具体的な特徴セットを出力 ----
print(f"\n全{nP}特徴で欠損ゼロの言語: {int(present.all(axis=1).sum())}")
print("\n=== 貪欲法で選んだ特徴セット（完全ケースを保つ） ===")
for target in [5, 10, 15, 20]:
    cols = [colnames[c] for c in chosen[:target]]
    comp = int(present[cols].all(axis=1).sum())
    print(f"\n■ k={target}特徴 → 欠損ゼロ言語 {comp}")
    for cid in cols:
        print(f"   {cid:6s} {pn.get(cid,'')[:48]}")
