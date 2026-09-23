import cv2
import mediapipe as mp
import csv
import os
import time


# --------------------------------------------------
# MediaPipe setup
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


MODEL_PATH = "models/hand_landmarker.task"


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)


# --------------------------------------------------
# Create dataset folder
# --------------------------------------------------

os.makedirs("data", exist_ok=True)

csv_file = "data/hand_landmarks.csv"


# --------------------------------------------------
# Create CSV file
# --------------------------------------------------

file_exists = os.path.exists(csv_file)

file = open(
    csv_file,
    "a",
    newline=""
)

writer = csv.writer(file)


# Header
if not file_exists:

    header = ["label"]

    for i in range(21):
        header.append(f"x{i}")

    for i in range(21):
        header.append(f"y{i}")

    for i in range(21):
        header.append(f"z{i}")

    writer.writerow(header)


# --------------------------------------------------
# Camera
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open camera.")
    exit()


print()
print("====================================")
print("      HAND DATA COLLECTOR")
print("====================================")
print()
print("Press O → collect OPEN hand")
print("Press F → collect FIST")
print("Press Q → quit")
print()


start_time = time.time()

current_label = None


# --------------------------------------------------
# Start MediaPipe
# --------------------------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.time() - start_time) * 1000
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # --------------------------------------------------
        # Keyboard controls
        # --------------------------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("o"):

            current_label = "OPEN"

            print("Collecting OPEN...")


        elif key == ord("f"):

            current_label = "FIST"

            print("Collecting FIST...")


        elif key == ord("q"):

            break


        # --------------------------------------------------
        # Extract landmarks
        # --------------------------------------------------

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            features = []

            for landmark in hand:

                features.append(landmark.x)
                features.append(landmark.y)
                features.append(landmark.z)


            # --------------------------------------------------
            # Save data
            # --------------------------------------------------

            if current_label is not None:

                writer.writerow(
                    [current_label] + features
                )

                file.flush()


                cv2.putText(
                    frame,
                    f"Recording: {current_label}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Press O or F to record",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )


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


        # --------------------------------------------------
        # Display
        # --------------------------------------------------

        cv2.imshow(
            "Hand Dataset Collector",
            frame
        )


# --------------------------------------------------
# Cleanup
# --------------------------------------------------

file.close()

cap.release()

cv2.destroyAllWindows()

print()
print("Dataset collection stopped.")
print(f"Dataset saved to: {csv_file}")