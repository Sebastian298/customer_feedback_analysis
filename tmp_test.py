"""Quick prediction verification script."""
from src.data.preprocessor import prepare_dataset
from src.model.trainer import train_model
from src.model.predictor import SentimentPredictor
from pathlib import Path

csv = Path("data/customer_feedback.csv")
X_tr, X_val, y_tr, y_val, vocab = prepare_dataset(csv)
_, m = train_model(X_tr, X_val, y_tr, y_val, vocab_size=len(vocab))
print(f"Best val_acc: {m.best_val_accuracy:.2%}")

predictor = SentimentPredictor()

tests = [
    "Absolutely love this product! Best purchase I made this year.",
    "Terrible experience. The item arrived broken and customer support was unhelpful.",
    "Great quality and fast shipping. Will definitely buy again.",
    "Not worth the price. The product stopped working after two days.",
    "Outstanding support team! They went above and beyond to help me.",
    "Worst customer experience ever. They refused to process my refund.",
]

print()
for text in tests:
    result = predictor.predict(text)
    label = result["sentiment"]
    conf = result["confidence"]
    print(f"  {label:>8} ({conf:.1%}): {text[:65]}")
