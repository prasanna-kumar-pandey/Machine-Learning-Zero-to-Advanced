# Day 077 · Text Classification and Sentiment Analysis — A rule-based sentiment analyser (how VADER works)
# Run: python example_2.py

LEXICON = {"good": 2, "great": 3, "excellent": 3, "love": 3, "happy": 2, "bad": -2, "terrible": -3, "hate": -3, "slow": -1, "boring": -2}
BOOST = {"very": 1.5, "really": 1.4, "extremely": 1.8, "slightly": 0.6}
NEGATE = {"not", "never", "no", "isn't", "don't"}

def sentiment(text):
    words = text.lower().replace(",", " ").split()
    score = 0.0
    for i, w in enumerate(words):
        if w in LEXICON:
            s = LEXICON[w]
            if i > 0 and words[i - 1] in BOOST:
                s *= BOOST[words[i - 1]]
            if any(x in NEGATE for x in words[max(0, i - 3):i]):
                s *= -0.7
            score += s
    return round(score, 2), "positive" if score > 0.5 else "negative" if score < -0.5 else "neutral"

for t in ["The course is very good", "not good at all", "really terrible and slow", "I don't hate it", "it is a course"]:
    print(f"{t:<26} -> {sentiment(t)}")
