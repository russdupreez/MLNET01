import joblib
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SAMPLE_DATA = [
    ("I love this product, it works great!", "positive"),
    ("This is the best purchase I have made.", "positive"),
    ("Amazing quality and fantastic service.", "positive"),
    ("The experience was wonderful and I am very happy.", "positive"),
    ("I hate this, it is terrible.", "negative"),
    ("Very disappointed with the performance.", "negative"),
    ("The product broke after one day.", "negative"),
    ("I will never buy this again.", "negative"),
]


def build_model():
    texts, labels = zip(*SAMPLE_DATA)
    pipeline = make_pipeline(CountVectorizer(), LogisticRegression(max_iter=500))
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    return pipeline, score


def predict_sentiment(model, text: str) -> str:
    return model.predict([text])[0]


def save_model(model, path: str = "sentiment_model.joblib") -> str:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return str(output_path)


def load_model(path: str = "sentiment_model.joblib"):
    return joblib.load(path)


if __name__ == "__main__":
    model, accuracy = build_model()
    print(f"Model trained with accuracy: {accuracy:.2f}")
    model_path = save_model(model)
    print(f"Saved trained model to: {model_path}")

    sample_texts = [
        "I had a fantastic time and the product exceeded expectations.",
        "The support was awful and the item arrived damaged.",
    ]
    for text in sample_texts:
        print(f"\nText: {text}")
        print(f"Predicted sentiment: {predict_sentiment(model, text)}")

    custom_text = "The product quality was disappointing and I would not recommend it."
    print(f"\nCustom prediction example: {predict_sentiment(model, custom_text)}")
