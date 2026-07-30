import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ==========================
# PREPROCESSING FUNCTION
# ==========================
def preprocess_twitter(text):
    text = str(text).lower()

    # Remove mentions
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove RT
    text = re.sub(r'\brt\b', '', text)

    # Remove hashtags symbol but keep the word
    text = re.sub(r'#', '', text)

    # Remove punctuation
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    return text.strip()


# ==========================
# LOAD DATASET
# ==========================
df_twitter = pd.read_csv("twitter_m/Twitter_Data.csv")

# Remove missing rows
df_twitter = df_twitter.dropna(subset=["clean_text", "category"])

print("\nAvailable Labels:")
print(df_twitter["category"].unique())

print("\nClass Distribution:")
print(df_twitter["category"].value_counts())


# ==========================
# CLEAN DATA
# ==========================
df_twitter["clean_text"] = df_twitter["clean_text"].apply(preprocess_twitter)


# ==========================
# VECTORIZE
# ==========================
twitter_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1,2),
    max_features=20000,
    min_df=2
)

X = twitter_vectorizer.fit_transform(df_twitter["clean_text"])
y = df_twitter["category"]


# ==========================
# TRAIN / TEST SPLIT
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================
# TRAIN MODEL
# ==========================
twitter_model = LogisticRegression(
    max_iter=3000,
    class_weight="balanced",
    random_state=42,
    C=2.0
)

twitter_model.fit(X_train, y_train)


# ==========================
# SAVE MODEL
# ==========================
joblib.dump(twitter_model, "twitter_sentiment_model.pkl")
joblib.dump(twitter_vectorizer, "twitter_vectorizer.pkl")


# ==========================
# TEST A SAMPLE
# ==========================
test_tweet = "Just got promoted at work! Hard work really pays off. #Blessed"

cleaned = preprocess_twitter(test_tweet)

vec = twitter_vectorizer.transform([cleaned])

prediction = twitter_model.predict(vec)[0]

print("\n==============================")
print("TEST TWEET")
print(test_tweet)
print("RAW PREDICTION:", prediction)

mapping = {
    1.0: "Positive 😊",
    0.0: "Neutral 😐",
    -1.0: "Negative 😡"
}

print("LABEL:", mapping[prediction])
print("==============================")


# ==========================
# MODEL PERFORMANCE
# ==========================
predictions = twitter_model.predict(X_test)

print("\n--- Twitter Model Performance ---")

print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")

print(classification_report(y_test, predictions))


# ==========================
# PLOT
# ==========================
plt.figure(figsize=(8,5))

sns.countplot(x=df_twitter["category"])

plt.title("Twitter Sentiment Distribution")

plt.show()


# ==========================
# INTERACTIVE TOOL
# ==========================
while True:

    print("\n" + "=" * 35)
    print("TWITTER SENTIMENT TOOL")
    print("=" * 35)
    print("1. Analyze a Tweet")
    print("2. Analyze a CSV")
    print("3. Exit")

    choice = input("Select an option: ")

    if choice == "1":

        text = input("\nEnter Tweet: ")

        cleaned = preprocess_twitter(text)

        vec = twitter_vectorizer.transform([cleaned])

        prediction = twitter_model.predict(vec)[0]

        print("\nPrediction:", mapping[prediction])

    elif choice == "2":

        path = input("CSV Path: ")

        try:

            df = pd.read_csv(path)

            col = input("Tweet Column Name: ")

            df = df.dropna(subset=[col])

            X_new = twitter_vectorizer.transform(
                df[col].apply(preprocess_twitter)
            )

            df["Prediction"] = twitter_model.predict(X_new)

            df["Prediction"] = df["Prediction"].map(mapping)

            print("\nSummary")

            print(df["Prediction"].value_counts())

            df.to_csv("twitter_results.csv", index=False)

            print("\nSaved as twitter_results.csv")

        except Exception as e:

            print("Error:", e)

    elif choice == "3":

        break

    else:

        print("Invalid Option")