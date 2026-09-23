import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path


# ============================================================
# 1. Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "synthetic" / "synthetic_hand_sequences_train.npz"
VAL_PATH = BASE_DIR / "data" / "synthetic" / "synthetic_hand_sequences_val.npz"
TEST_PATH = BASE_DIR / "data" / "synthetic" / "synthetic_hand_sequences_test.npz"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "fist_prediction.keras"


# ============================================================
# 2. Load dataset
# ============================================================

print("Loading dataset...")

train_data = np.load(TRAIN_PATH)
val_data = np.load(VAL_PATH)
test_data = np.load(TEST_PATH)

X_train = train_data["X"]
y_train = train_data["y"]

X_val = val_data["X"]
y_val = val_data["y"]

X_test = test_data["X"]
y_test = test_data["y"]


print()
print("Dataset loaded successfully.")
print("--------------------------------")
print("Training data :", X_train.shape)
print("Training labels:", y_train.shape)

print("Validation data :", X_val.shape)
print("Validation labels:", y_val.shape)

print("Test data :", X_test.shape)
print("Test labels:", y_test.shape)
print()


# ============================================================
# 3. Convert to float32
# ============================================================

X_train = X_train.astype(np.float32)
X_val = X_val.astype(np.float32)
X_test = X_test.astype(np.float32)

y_train = y_train.astype(np.float32)
y_val = y_val.astype(np.float32)
y_test = y_test.astype(np.float32)


# ============================================================
# 4. Build LSTM model
# ============================================================

print("Building LSTM model...")

model = keras.Sequential([
    
    keras.Input(shape=(None, 63)),

    layers.LSTM(
        64,
        return_sequences=True
    ),

    layers.Dropout(0.2),

    layers.LSTM(
        32
    ),

    layers.Dropout(0.2),

    layers.Dense(
        16,
        activation="relu"
    ),

    layers.Dense(
        1,
        activation="sigmoid"
    )
])


# ============================================================
# 5. Compile model
# ============================================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 6. Display model
# ============================================================

model.summary()


# ============================================================
# 7. Callbacks
# ============================================================

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# ============================================================
# 8. Train
# ============================================================

print()
print("Starting training...")
print()

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=30,

    batch_size=64,

    callbacks=[
        early_stopping
    ],

    verbose=1
)


# ============================================================
# 9. Evaluate
# ============================================================

print()
print("================================")
print("FINAL TEST EVALUATION")
print("================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)


print()
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
print()


# ============================================================
# 10. Save model
# ============================================================

model.save(MODEL_PATH)

print("Model saved successfully!")
print()
print(f"Location:")
print(MODEL_PATH)