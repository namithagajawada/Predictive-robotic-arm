import numpy as np
import tensorflow as tf
from pathlib import Path


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fist_prediction.keras"

TEST_PATH = (
    BASE_DIR
    / "data"
    / "synthetic"
    / "synthetic_hand_sequences_test.npz"
)


# ============================================================
# Load model
# ============================================================

print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# Load test data
# ============================================================

data = np.load(TEST_PATH)

X_test = data["X"]
y_test = data["y"]


print()
print("Test data:", X_test.shape)
print("Labels:", y_test.shape)


# ============================================================
# Prediction percentages
# ============================================================

percentages = [
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100
]


# ============================================================
# Evaluate each stage
# ============================================================

print()
print("=" * 65)
print("        EARLY FIST PREDICTION EVALUATION")
print("=" * 65)

print()

for percentage in percentages:

    # Number of frames to reveal
    frames = int(
        30 * percentage / 100
    )

    # Take first N frames
    X_partial = X_test[:, :frames, :]

    # Predict
    probabilities = model.predict(
        X_partial,
        verbose=0
    ).flatten()

    # Convert probability to class
    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # Accuracy
    accuracy = np.mean(
        predictions == y_test
    )

    # Average confidence
    confidence = np.mean(
        np.maximum(
            probabilities,
            1 - probabilities
        )
    )

    print(
        f"{percentage:>3}% movement "
        f"({frames:>2} frames) "
        f"| Accuracy: {accuracy * 100:6.2f}% "
        f"| Avg confidence: {confidence * 100:6.2f}%"
    )


print()
print("=" * 65)
print("Evaluation complete.")
print("=" * 65)