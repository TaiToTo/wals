"""ml_10: 地域ごとの類型クラスタ。全言語をラベル表示。
WALSの地理区分は Macroarea(6種) のみ。Europe/Asia は緯度経度から派生させる。"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from adjustText import adjust_text

LM = {
    "jpn": "日本語", "kor": "韓国語", "tur": "トルコ語", "hin": "ヒンディー語",
    "eng": "英語", "ger": "ドイツ語", "rus": "ロシア語", "fre": "フランス語",
    "mnd": "中国語", "fin": "フィンランド語", "bsq": "バスク語", "aeg": "アラビア語",
    "swa": "スワヒリ語", "ind": "インドネシア語", "qim": "ケチュア語", "nht": "ナワトル語",
    "prs": "ペルシャ語", "ukr": "ウクライナ語", "pol": "ポーランド語", "spa": "スペイン語",
    "por": "ポルトガル語", "grk": "ギリシャ語", "rom": "ルーマニア語", "yor": "ヨルバ語",
    "tag": "タガログ語", "haw": "ハワイ語", "vie": "ベトナム語", "tha": "タイ語",
    "hun": "ハンガリー語", "geo": "ジョージア語",
}

values = pd.read_csv("cldf/values.csv", low_memory=False)
langs  = pd.read_csv("cldf/languages.csv", low_memory=False)
wide = values.pivot_table(index="Language_ID", columns="Parameter_ID", values="Value", aggfunc="first")
cov = wide.notna().sum(axis=0)
feats = cov[cov >= 300].index.tolist()
sub = wide[feats]
fill = sub.notna().mean(axis=1)
sub = sub.loc[fill[fill >= 0.5].index]
sub_imp = sub.apply(lambda c: c.fillna(c.mode().iloc[0]))
cat = sub_imp.astype("category").apply(lambda c: c.cat.codes)
Dall = pd.DataFrame(squareform(pdist(cat.values, metric="hamming")),
                    index=sub.index, columns=sub.index)
meta = langs.set_index("ID").loc[sub.index].copy()

# Eurasia を緯度経度で Europe / Asia に派生分割
def region(r):
    a = r.Macroarea
    if a != "Eurasia":
        return a
    lon, lat = r.Longitude, r.Latitude
    if pd.notna(lon) and pd.notna(lat) and (-25 <= lon <= 60) and (lat >= 38):
        return "Europe(派生)"
    return "Asia(派生)"
meta["Region"] = meta.apply(region, axis=1)

REGIONS = ["Europe(派生)", "Asia(派生)", "Africa", "Papunesia",
           "North America", "South America", "Australia"]
fig, axes = plt.subplots(2, 4, figsize=(30, 16))
axes = axes.ravel()

for k, area in enumerate(REGIONS):
    ax = axes[k]
    ids = meta[meta.Region == area].index.tolist()
    fam = meta.loc[ids, "Family"].fillna("?")
    Dm = Dall.loc[ids, ids].values
    P = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
            n_init=4, max_iter=300).fit_transform(Dm)
    pos = {i: P[n] for n, i in enumerate(ids)}
    top_fams = fam.value_counts().head(7).index.tolist()
    cmap = plt.cm.tab10(np.linspace(0, 1, len(top_fams)))
    fcol = dict(zip(top_fams, cmap))
    for i in ids:
        ax.scatter(*pos[i], s=45, color=fcol.get(fam.loc[i], "#cccccc"),
                   alpha=.85, edgecolor="none", zorder=2)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                      markersize=9, label=f[:16]) for f, c in fcol.items()]
    ax.legend(handles=handles, fontsize=7, loc="best", title="語族")
    # 全言語にラベル（ランドマークは日本語太字＋★、他は英語名）
    texts = []
    for i in ids:
        x, y = pos[i]
        if i in LM:
            ax.scatter([x], [y], s=150, marker="*", color="black", zorder=4)
            texts.append(ax.text(x, y, LM[i], fontsize=8, fontweight="bold", zorder=5))
        else:
            texts.append(ax.text(x, y, meta.loc[i, "Name"][:14], fontsize=5,
                                  color="#444", zorder=3))
    adjust_text(texts, ax=ax, expand=(1.05, 1.15),
                arrowprops=dict(arrowstyle="-", color="gray", lw=.3))
    ax.set_title(f"{area}（{len(ids)}言語）", fontsize=14)
    ax.set_xticks([]); ax.set_yticks([])

axes[-1].axis("off")
fig.suptitle("ml_10｜地域ごとの類型クラスタ（MDS, 色=語族, ★=ランドマーク, 全言語ラベル）\n"
             "WALSの地理区分はMacroarea(6種)のみ。Europe/Asiaは緯度経度から派生", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("figures/ml_10_regional.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print("saved: figures/ml_10_regional.png")
