import cv2
import mediapipe as mp
import time


# --------------------------------------------------
# MediaPipe configuration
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
# Start camera
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

print("Camera started.")
print("Show your hand.")
print("Press Q to quit.")


start_time = time.time()


# --------------------------------------------------
# Start Hand Landmarker
# --------------------------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame.")
            break

        # Mirror image
        frame = cv2.flip(frame, 1)

        # OpenCV BGR → RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Convert to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp
        timestamp_ms = int(
            (time.time() - start_time) * 1000
        )

        # Detect hand
        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )


        # --------------------------------------------------
        # Process landmarks
        # --------------------------------------------------

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Store 63 values
            features = []

            for landmark in hand:

                features.append(landmark.x)
                features.append(landmark.y)
                features.append(landmark.z)


            # Make sure we have 63 values
            if len(features) == 63:

                cv2.putText(
                    frame,
                    "63 features extracted",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )


                # Display first few values
                text = (
                    f"x1={features[0]:.3f} "
                    f"y1={features[1]:.3f} "
                    f"z1={features[2]:.3f}"
                )

                cv2.putText(
                    frame,
                    text,
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )


                # Print only occasionally
                if timestamp_ms % 1000 < 30:

                    print(
                        "Landmarks extracted:",
                        len(features),
                        "features"
                    )

                    print(
                        "First landmark:",
                        features[0],
                        features[1],
                        features[2]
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
            "Landmark Extraction",
            frame
        )


        # Q → quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# --------------------------------------------------
# Cleanup
# --------------------------------------------------

cap.release()
cv2.destroyAllWindows()

print("Landmark extraction stopped.")   