import cv2
import mediapipe as mp
import tensorflow as tf
import numpy as np
import time
from collections import deque
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "fist_prediction.keras"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading LSTM model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("LSTM model loaded successfully.")


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# SEQUENCE
# ============================================================

sequence = deque(
    maxlen=30
)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open camera.")
    exit()


print()
print("==========================================")
print("       LIVE EARLY FIST PREDICTION")
print("==========================================")
print()
print("1. Keep your hand OPEN.")
print("2. Slowly close your hand.")
print("3. Watch the probability change.")
print("4. Press Q to quit.")
print()


start_time = time.time()


# ============================================================
# PREDICTION HISTORY
# ============================================================

prediction_history = []


# ============================================================
# HELPER
# ============================================================

def extract_features(hand_landmarks):

    features = []

    for landmark in hand_landmarks:

        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)

    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# MEDIAPIPE
# ============================================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            break


        # ----------------------------------------------------
        # Mirror camera
        # ----------------------------------------------------

        frame = cv2.flip(
            frame,
            1
        )


        # ----------------------------------------------------
        # RGB
        # ----------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )


        # ----------------------------------------------------
        # Timestamp
        # ----------------------------------------------------

        timestamp_ms = int(
            (time.time() - start_time) * 1000
        )


        # ----------------------------------------------------
        # Detect
        # ----------------------------------------------------

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # ====================================================
        # HAND DETECTED
        # ====================================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]


            # ------------------------------------------------
            # Extract 63 features
            # ------------------------------------------------

            features = extract_features(
                hand
            )


            sequence.append(
                features
            )


            current_frames = len(sequence)


            # ------------------------------------------------
            # Draw landmarks
            # ------------------------------------------------

            h, w, _ = frame.shape

            for landmark in hand:

                x = int(
                    landmark.x * w
                )

                y = int(
                    landmark.y * h
                )

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )


            # =================================================
            # PREDICTION
            # =================================================

            if current_frames >= 5:

                input_sequence = np.array(
                    sequence,
                    dtype=np.float32
                )

                input_sequence = np.expand_dims(
                    input_sequence,
                    axis=0
                )


                probability = float(
                    model.predict(
                        input_sequence,
                        verbose=0
                    )[0][0]
                )


                fist_probability = (
                    probability * 100
                )

                open_probability = (
                    (1 - probability) * 100
                )


                # ---------------------------------------------
                # Prediction
                # ---------------------------------------------

                if probability >= 0.5:

                    prediction = "FIST"

                else:

                    prediction = "OPEN"


                confidence = max(
                    fist_probability,
                    open_probability
                )


                # ---------------------------------------------
                # Save history
                # ---------------------------------------------

                prediction_history.append(
                    (
                        current_frames,
                        fist_probability
                    )
                )


                # Keep only last 30
                if len(prediction_history) > 30:

                    prediction_history.pop(0)


                # =================================================
                # DISPLAY
                # =================================================

                cv2.putText(
                    frame,
                    f"Prediction: {prediction}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"FIST: {fist_probability:.1f}%",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 255),
                    2
                )


                cv2.putText(
                    frame,
                    f"OPEN: {open_probability:.1f}%",
                    (20, 108),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 255),
                    2
                )


                cv2.putText(
                    frame,
                    f"Frames: {current_frames}/30",
                    (20, 141),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 0),
                    2
                )


                cv2.putText(
                    frame,
                    f"Confidence: {confidence:.1f}%",
                    (20, 174),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.70,
                    (255, 255, 255),
                    2
                )


                # =================================================
                # EARLY PREDICTION STATUS
                # =================================================

                if current_frames < 10:

                    status = "EARLY OBSERVATION"

                elif current_frames < 20:

                    status = "EARLY PREDICTION"

                else:

                    status = "STRONGER EVIDENCE"


                cv2.putText(
                    frame,
                    status,
                    (20, 207),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )


                # =================================================
                # SIMPLE PROBABILITY BAR
                # =================================================

                bar_x = 20
                bar_y = 235

                bar_width = 300
                bar_height = 25


                cv2.rectangle(
                    frame,
                    (
                        bar_x,
                        bar_y
                    ),
                    (
                        bar_x + bar_width,
                        bar_y + bar_height
                    ),
                    (255, 255, 255),
                    2
                )


                filled_width = int(
                    bar_width *
                    probability
                )


                cv2.rectangle(
                    frame,
                    (
                        bar_x,
                        bar_y
                    ),
                    (
                        bar_x + filled_width,
                        bar_y + bar_height
                    ),
                    (0, 255, 0),
                    -1
                )


                cv2.putText(
                    frame,
                    "FIST probability",
                    (
                        bar_x,
                        bar_y + 50
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )


            else:

                cv2.putText(
                    frame,
                    "Collecting movement...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )


                cv2.putText(
                    frame,
                    f"Frames: {current_frames}/30",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )


        # ====================================================
        # NO HAND
        # ====================================================

        else:

            cv2.putText(
                frame,
                "No hand detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )


        # ====================================================
        # SHOW
        # ====================================================

        cv2.imshow(
            "AI Predictive Robotic Arm - Live Prediction",
            frame
        )


        # ====================================================
        # QUIT
        # ====================================================

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print()
print("Live prediction stopped.")