# -*- coding: utf-8 -*-
"""
电商评论文本分析 pipeline 骨架
复刻老师说的三种文本分析方法：词频法 + 词嵌入法(word2vec) + 情感分析
数据：京东手机类商品评论 1000 条（真实公开数据）
"""
import pandas as pd
import jieba
import re
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# ---------- 中文字体 ----------
for fp in ["/System/Library/Fonts/PingFang.ttc",
           "/System/Library/Fonts/STHeiti Medium.ttc",
           "/Library/Fonts/Arial Unicode.ttf"]:
    try:
        font_manager.fontManager.addfont(fp)
        break
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "STHeiti", "Heiti SC"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 读取数据 ----------
df = pd.read_csv("评论_1000条.csv", encoding="utf-8-sig")
comments = df["content"].astype(str).tolist()
scores = df["score"].astype(int).tolist()
print(f"载入评论 {len(comments)} 条")

# ---------- 停用词 ----------
stopwords = set()
try:
    with open("哈工大停用词表.txt", encoding="utf-8") as f:
        stopwords = set(line.strip() for line in f if line.strip())
except Exception:
    pass
stopwords |= {"手机", "京东", "买", "东西", "就是", "还是", "一个", "没有",
              "可以", "真的", "挺", "很", "也", "都", "还", "了", "的", "是", "啊", "吧"}

# ---------- 1. 词频法：jieba 分词 + 高频词 ----------
def clean(t):
    t = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", t)
    return t

all_words = []
for c in comments:
    for w in jieba.cut(clean(c)):
        w = w.strip()
        if len(w) >= 2 and w not in stopwords and not w.isdigit():
            all_words.append(w)

freq = Counter(all_words)
top_words = freq.most_common(30)
print("\n=== 高频词 TOP 20 ===")
for w, n in top_words[:20]:
    print(f"  {w}: {n}")

# 保存词频表
freq_df = pd.DataFrame(freq.most_common(200), columns=["词", "频次"])
freq_df.to_csv("词频统计.csv", index=False, encoding="utf-8-sig")

# ---------- 2. 词云（matplotlib 手写词云） ----------
def draw_wordcloud(freq, outfile):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    words = freq.most_common(120)
    if not words:
        return
    max_n = words[0][1]
    rng = np.random.RandomState(7)
    for w, n in words:
        size = 10 + 40 * (n / max_n) ** 0.6
        x = rng.uniform(5, 95)
        y = rng.uniform(5, 95)
        ax.text(x, y, w, fontsize=size, ha="center", va="center",
                alpha=0.85, color=plt.cm.viridis(rng.rand()))
    ax.set_title("京东评论高频词云", fontsize=20, pad=15)
    plt.tight_layout()
    plt.savefig(outfile, dpi=130, bbox_inches="tight")
    plt.close()
    print("词云已保存:", outfile)

draw_wordcloud(freq, "词云.png")

# ---------- 3. 情感分析：SnowNLP ----------
from snownlp import SnowNLP

def sentiment(text):
    return SnowNLP(text).sentiments

pos_scores, neg_scores = [], []
sentiments = []
for c in comments:
    s = sentiment(c)
    sentiments.append(s)
    if s >= 0.5:
        pos_scores.append(s)
    else:
        neg_scores.append(s)

df["情感得分"] = sentiments
df["情感倾向"] = ["正面" if s >= 0.5 else "负面" for s in sentiments]
df.to_csv("评论_情感分析结果.csv", index=False, encoding="utf-8-sig")

print(f"\n=== 情感分析（SnowNLP） ===")
print(f"正面评论: {len(pos_scores)} 条 ({len(pos_scores)/len(sentiments)*100:.1f}%)")
print(f"负面评论: {len(neg_scores)} 条 ({len(neg_scores)/len(sentiments)*100:.1f}%)")

# ---------- 4. 情感 vs 星级对照（验证方法） ----------
df["星级档次"] = df["score"].map(lambda x: "好评(4-5星)" if x >= 4 else ("中评(3星)" if x == 3 else "差评(1-2星)"))
pivot = df.groupby("星级档次")["情感得分"].agg(["mean", "count"])
print("\n=== 情感得分 vs 用户星级 ===")
print(pivot.round(3).to_string())

# 可视化：情感得分分布直方图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(sentiments, bins=30, color="#378ADD", edgecolor="white")
axes[0].axvline(0.5, color="red", linestyle="--", label="正负分界 0.5")
axes[0].set_title("评论情感得分分布", fontsize=15)
axes[0].set_xlabel("情感得分(0负面~1正面)")
axes[0].set_ylabel("评论数")
axes[0].legend()

# 星级 vs 平均情感得分 柱状图
order = ["差评(1-2星)", "中评(3星)", "好评(4-5星)"]
means = [pivot.loc[o, "mean"] if o in pivot.index else 0 for o in order]
counts = [int(pivot.loc[o, "count"]) if o in pivot.index else 0 for o in order]
bars = axes[1].bar(order, means, color=["#E24B4A", "#EF9F27", "#1D9E75"])
for b, c in zip(bars, counts):
    axes[1].text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f"n={c}",
                 ha="center", fontsize=10)
axes[1].set_title("不同星级评论的平均情感得分", fontsize=15)
axes[1].set_ylabel("平均情感得分")
axes[1].set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig("情感分析结果.png", dpi=130, bbox_inches="tight")
plt.close()
print("情感分析图已保存: 情感分析结果.png")

# ---------- 5. 词嵌入法：word2vec 相似度（老师说的"看哪两类词相关性最高"） ----------
print("\n=== 词嵌入法（word2vec 语义相似度） ===")
try:
    from gensim.models import Word2Vec
    tokenized = [[w for w in jieba.cut(clean(c)) if len(w) >= 2 and w not in stopwords]
                 for c in comments]
    model = Word2Vec(tokenized, vector_size=100, window=5, min_count=5, workers=4, seed=42)
    print(f"训练完成，词表大小: {len(model.wv)}")

    # 电商评论里关注的主题词（物流/外观/屏幕/电池/客服等）
    targets = ["物流", "快递", "屏幕", "电池", "外观", "客服", "质量", "价格", "拍照", "续航"]
    print("\n与「物流」最相关的词：")
    for w, sim in model.wv.most_similar("物流", topn=8):
        print(f"  {w}: {sim:.3f}")
    print("\n与「屏幕」最相关的词：")
    for w, sim in model.wv.most_similar("屏幕", topn=8):
        print(f"  {w}: {sim:.3f}")

    # 两两主题词相关性矩阵
    print("\n主题词两两相似度矩阵：")
    import itertools
    pairs = []
    for a, b in itertools.combinations(targets, 2):
        try:
            sim = model.wv.similarity(a, b)
            pairs.append((a, b, sim))
        except KeyError:
            pass
    pairs_sorted = sorted(pairs, key=lambda x: -x[2])
    for a, b, sim in pairs_sorted[:10]:
        print(f"  {a} <-> {b}: {sim:.3f}")

    model.save("word2vec.model")
    print("\nword2vec 模型已保存: word2vec.model")
except Exception as e:
    print("word2vec 部分失败:", e)

print("\n=== pipeline 全部完成 ===")
