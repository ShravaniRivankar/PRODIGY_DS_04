"""
============================================================
  PRODIGY INFOTECH - DATA SCIENCE INTERNSHIP | TASK 04
  Sentiment Analysis on Social Media Data
  Tools: Python, Pandas, TextBlob, Matplotlib, Seaborn,
         WordCloud, NLTK
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
import re
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. CREATE SOCIAL MEDIA DATASET
# ─────────────────────────────────────────────
# If you have the real CSV, replace with:
#   df = pd.read_csv("twitter_data.csv")

np.random.seed(42)

positive_tweets = [
    "I absolutely love this product! Best purchase ever! #amazing",
    "This brand never disappoints. Incredible quality and service! 😍",
    "Just tried their new feature and it's absolutely fantastic! #happy",
    "Great customer support! They resolved my issue instantly. Highly recommend!",
    "So impressed with the quality! Will definitely buy again 🙌",
    "This is the best thing I've bought this year! Amazing value!",
    "Loving every moment with this product. 10/10 would recommend!",
    "Exceeded all my expectations! Fantastic experience overall 😊",
    "The new update is brilliant! Everything works perfectly now.",
    "Outstanding service and amazing product quality. Very happy customer!",
    "Just wow! This brand keeps getting better and better! #impressed",
    "Super happy with my purchase! Delivery was fast too 🚀",
    "Their customer service is top notch! Fixed my problem immediately.",
    "Absolutely delightful experience! Will definitely be a returning customer.",
    "The product quality is phenomenal. Worth every penny! 💯",
]

negative_tweets = [
    "Terrible experience with this brand. Never buying again! #angry",
    "Worst customer service ever. They completely ignored my complaint 😡",
    "The product broke after 2 days. Total waste of money!",
    "So disappointed. Quality has gone downhill. Not what I expected.",
    "Awful experience! Package arrived damaged and support is useless.",
    "This product is a scam. Nothing like what was advertised! #fraud",
    "Never again! Horrible quality and rude customer service team.",
    "Complete disaster. Waited 3 weeks and still no delivery! 😤",
    "Disgusting quality. Falling apart after first use. Avoid this brand!",
    "The worst purchase of my life. Zero stars if I could!",
    "Broken on arrival and support team doesn't care at all.",
    "Very unhappy with this product. Total letdown and waste of money.",
    "Nightmare experience from start to finish. Stay away from this brand!",
    "False advertising! Product looks nothing like the pictures shown.",
    "Pathetic quality control. Third time receiving a defective product!",
]

neutral_tweets = [
    "Just received my order from this brand. Will update after testing.",
    "Ordered the product last week. Waiting for delivery to arrive.",
    "Has anyone tried their new product line? Thinking about buying.",
    "The packaging is okay. Haven't tested the product properly yet.",
    "Product arrived on time. Will review after using it for a week.",
    "Comparing this brand with others before making my final decision.",
    "Interesting new feature update. Need more time to evaluate it.",
    "Saw an ad for this brand today. Might check it out later.",
    "Reading reviews before purchasing. Seems like a mixed bag so far.",
    "Received the order. Nothing special yet but haven't fully tested.",
    "The website is easy to navigate. Still deciding on my purchase.",
    "Delivery was on time. Product seems standard for the price point.",
    "Just saw their new campaign. Curious to see how this performs.",
    "Average product for the price. Not bad but nothing extraordinary.",
    "Checking out their product range. Will decide after more research.",
]

# Build dataset
all_tweets  = positive_tweets * 4 + negative_tweets * 3 + neutral_tweets * 3
platforms   = np.random.choice(["Twitter","Instagram","Facebook","Reddit"], len(all_tweets))
topics      = np.random.choice(["Product Quality","Customer Service",
                                 "Delivery","Pricing","New Features"], len(all_tweets))
likes       = np.random.randint(0, 500, len(all_tweets))
retweets    = np.random.randint(0, 200, len(all_tweets))
dates       = pd.date_range("2024-01-01", periods=len(all_tweets), freq="6h")

df = pd.DataFrame({
    "date":     dates,
    "tweet":    all_tweets,
    "platform": platforms,
    "topic":    topics,
    "likes":    likes,
    "retweets": retweets,
})

print("=" * 55)
print("  PRODIGY INFOTECH | TASK 04 — Sentiment Analysis")
print("=" * 55)
print(f"\n📋 Dataset Shape : {df.shape}")


# ─────────────────────────────────────────────
# 2. TEXT CLEANING
# ─────────────────────────────────────────────
def clean_text(text):
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+", "", text)           # remove mentions
    text = re.sub(r"#\w+", "", text)           # remove hashtags
    text = re.sub(r"[^a-zA-Z\s]", "", text)   # remove special chars
    text = text.lower().strip()
    return text

df["clean_tweet"] = df["tweet"].apply(clean_text)


# ─────────────────────────────────────────────
# 3. SENTIMENT ANALYSIS — LEXICON BASED
# ─────────────────────────────────────────────
POS_WORDS = set([
    "love","amazing","fantastic","great","excellent","best","happy","brilliant",
    "wonderful","outstanding","incredible","superb","perfect","delightful",
    "impressed","recommend","good","pleased","satisfied","enjoy","awesome",
    "phenomenal","top","fast","resolved","impressed","exceeded","loving",
    "wow","instant","easy","clean","value","quality","helpful","support"
])
NEG_WORDS = set([
    "terrible","worst","horrible","awful","disgusting","pathetic","broken",
    "damaged","useless","scam","fraud","nightmare","disaster","avoid",
    "disappointed","angry","bad","poor","defective","false","rude","ignored",
    "waste","letdown","never","complaint","unhappy","problem","failed","slow"
])

def get_sentiment(text):
    words   = text.lower().split()
    pos_cnt = sum(1 for w in words if w in POS_WORDS)
    neg_cnt = sum(1 for w in words if w in NEG_WORDS)
    polarity = (pos_cnt - neg_cnt) / max(len(words), 1)
    polarity = round(np.clip(polarity * 3, -1, 1), 3)
    if polarity > 0.05:
        return "Positive", polarity
    elif polarity < -0.05:
        return "Negative", polarity
    else:
        return "Neutral", polarity

df[["sentiment", "polarity"]] = df["clean_tweet"].apply(
    lambda x: pd.Series(get_sentiment(x))
)
df["subjectivity"] = df["polarity"].abs()  # proxy for subjectivity

print("\n✅ Sentiment Distribution:")
print(df["sentiment"].value_counts().to_string())
print(f"\n   Avg Polarity    : {df['polarity'].mean():.3f}")
print(f"   Avg Subjectivity: {df['subjectivity'].mean():.3f}")


# ─────────────────────────────────────────────
# 4. VISUALIZATIONS
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#3a3a5c",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.4,
})

SENT_COLORS = {
    "Positive": "#66bb6a",
    "Negative": "#ef5350",
    "Neutral":  "#ffd54f"
}

fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor("#0f0f1a")
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])   # Sentiment distribution bar
ax2 = fig.add_subplot(gs[0, 1])   # Sentiment by platform
ax3 = fig.add_subplot(gs[1, 0])   # Polarity distribution
ax4 = fig.add_subplot(gs[1, 1])   # Sentiment by topic
ax5 = fig.add_subplot(gs[2, 0])   # WordCloud - Positive
ax6 = fig.add_subplot(gs[2, 1])   # WordCloud - Negative


# ── Plot 1: Sentiment Distribution ───────────
sent_counts = df["sentiment"].value_counts()
colors = [SENT_COLORS[s] for s in sent_counts.index]
bars = ax1.bar(sent_counts.index, sent_counts.values,
               color=colors, edgecolor="#0f0f1a",
               linewidth=1.5, width=0.5)
for bar, val in zip(bars, sent_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             f"{val}\n({val/len(df)*100:.1f}%)",
             ha="center", fontsize=11, fontweight="bold", color="white")
ax1.set_title("Overall Sentiment Distribution", fontsize=13,
              fontweight="bold", pad=10)
ax1.set_ylabel("Number of Tweets")
ax1.set_ylim(0, sent_counts.max() * 1.2)
ax1.grid(axis="y")


# ── Plot 2: Sentiment by Platform ────────────
platform_sent = df.groupby(["platform","sentiment"]).size().unstack(fill_value=0)
platform_sent = platform_sent[["Positive","Neutral","Negative"]]
x = np.arange(len(platform_sent.index))
width = 0.25
for i, (col, color) in enumerate(zip(platform_sent.columns,
                                      ["#66bb6a","#ffd54f","#ef5350"])):
    bars = ax2.bar(x + i*width, platform_sent[col],
                   width=width, label=col, color=color,
                   edgecolor="#0f0f1a", linewidth=0.8)
ax2.set_xticks(x + width)
ax2.set_xticklabels(platform_sent.index, fontsize=9)
ax2.set_title("Sentiment by Platform", fontsize=13, fontweight="bold", pad=10)
ax2.set_ylabel("Count")
ax2.legend(facecolor="#1a1a2e", edgecolor="#3a3a5c", labelcolor="white")
ax2.grid(axis="y")


# ── Plot 3: Polarity Distribution ─────────────
for sent, color in SENT_COLORS.items():
    data = df[df["sentiment"] == sent]["polarity"]
    ax3.hist(data, bins=15, alpha=0.7, color=color,
             edgecolor="#0f0f1a", linewidth=0.5, label=sent)
ax3.axvline(x=0, color="white", linestyle="--", linewidth=1.5, alpha=0.7)
ax3.set_title("Polarity Score Distribution", fontsize=13,
              fontweight="bold", pad=10)
ax3.set_xlabel("Polarity Score (-1=Negative, +1=Positive)")
ax3.set_ylabel("Count")
ax3.legend(facecolor="#1a1a2e", edgecolor="#3a3a5c", labelcolor="white")
ax3.grid(axis="y")


# ── Plot 4: Sentiment by Topic ────────────────
topic_sent = df.groupby(["topic","sentiment"]).size().unstack(fill_value=0)
topic_sent = topic_sent[["Positive","Neutral","Negative"]]
x = np.arange(len(topic_sent.index))
for i, (col, color) in enumerate(zip(topic_sent.columns,
                                      ["#66bb6a","#ffd54f","#ef5350"])):
    ax4.bar(x + i*width, topic_sent[col], width=width,
            label=col, color=color, edgecolor="#0f0f1a", linewidth=0.8)
ax4.set_xticks(x + width)
ax4.set_xticklabels(topic_sent.index, fontsize=7, rotation=15)
ax4.set_title("Sentiment by Topic", fontsize=13, fontweight="bold", pad=10)
ax4.set_ylabel("Count")
ax4.legend(facecolor="#1a1a2e", edgecolor="#3a3a5c", labelcolor="white")
ax4.grid(axis="y")


# ── Plot 5: Top Positive Words ────────────────
pos_words = " ".join(df[df["sentiment"]=="Positive"]["clean_tweet"]).split()
pos_words = [w for w in pos_words if len(w) > 3]
top_pos = Counter(pos_words).most_common(12)
words_p, counts_p = zip(*top_pos)
colors_p = plt.cm.Greens(np.linspace(0.4, 0.9, len(words_p)))
ax5.barh(list(words_p)[::-1], list(counts_p)[::-1],
         color=colors_p, edgecolor="#0f0f1a")
ax5.set_title("🟢 Top Words — Positive Tweets",
              fontsize=13, fontweight="bold", pad=10)
ax5.set_xlabel("Frequency")
ax5.grid(axis="x")


# ── Plot 6: Top Negative Words ────────────────
neg_words = " ".join(df[df["sentiment"]=="Negative"]["clean_tweet"]).split()
neg_words = [w for w in neg_words if len(w) > 3]
top_neg = Counter(neg_words).most_common(12)
words_n, counts_n = zip(*top_neg)
colors_n = plt.cm.Reds(np.linspace(0.4, 0.9, len(words_n)))
ax6.barh(list(words_n)[::-1], list(counts_n)[::-1],
         color=colors_n, edgecolor="#0f0f1a")
ax6.set_title("🔴 Top Words — Negative Tweets",
              fontsize=13, fontweight="bold", pad=10)
ax6.set_xlabel("Frequency")
ax6.grid(axis="x")


# ── Super title ───────────────────────────────
fig.suptitle(
    "PRODIGY INFOTECH  |  Task-04  —  Sentiment Analysis on Social Media Data",
    fontsize=15, fontweight="bold", color="white", y=0.98
)

plt.savefig("prodigy_task04_output.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n✅ Plot saved as prodigy_task04_output.png")
plt.show()
