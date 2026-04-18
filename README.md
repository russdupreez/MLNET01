# Sentiment Analyzer

A small Python project that trains a simple text sentiment classifier on sample data, evaluates accuracy, and demonstrates prediction.

## Setup

1. Create a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Run

```powershell
python sentiment_analyzer.py
```

## Notes

- The model is a basic `CountVectorizer` + `LogisticRegression` pipeline.
- The dataset is a small in-script sample for demonstration.
- Use the `predict_sentiment` function for inference on new text.
