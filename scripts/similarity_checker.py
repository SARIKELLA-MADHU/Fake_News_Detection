import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("../data/final_dataset.csv")

texts = df['text'].fillna("").tolist()

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(texts)


def find_similar_news(user_text, top_n=3):
    user_vec = vectorizer.transform([user_text])

    similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()

    threshold = 0.3

    filtered_indices = [
        i for i in range(len(similarities))
        if similarities[i] > threshold
    ]

    top_indices = sorted(filtered_indices, key=lambda i: similarities[i], reverse=True)[:top_n]
    results = []

    for idx in top_indices:
        results.append({
            "text": str(df.iloc[idx]['text']),
            "label": int(df.iloc[idx]['label']),   # ✅ FIX
            "score": float(similarities[idx])      # ✅ FIX
        })

    return results