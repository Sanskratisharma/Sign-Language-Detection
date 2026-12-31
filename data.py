
from function import *
import cv2

# Create directory for each action and sequence
for action in actions:
    for sequence in range(no_sequences):
        os.makedirs(
            os.path.join(DATA_PATH, action, str(sequence)),
            exist_ok=True
        )

# Initialize MediaPipe for two-hand detection
with mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    for action in actions:
        for sequence in range(no_sequences):

            # Read collected image
            image_path = f'Image/{action}/{sequence}.png'
            frame = cv2.imread(image_path)

            if frame is None:
                print(f'Warning: Image not found: {image_path}')
                continue

            # Detect hands
            image, results = mediapipe_detection(frame, hands)

            # Check hand detection
            if results.multi_hand_landmarks:
                print(
                    f'Hands detected: {action}, sequence {sequence}, '
                    f'count: {len(results.multi_hand_landmarks)}'
                )
            else:
                print(
                    f'No hand detected: {action}, sequence {sequence}'
                )

            # Draw hand landmarks
            draw_styles_landmarks(image, results)

            # Display collection status
            message = f'Processing {action} - Image {sequence}'

            cv2.putText(
                image,
                message,
                (15, 30),
                cv2.FONT_HERSHEY_COMPLEX,
                0.6,
                (0, 0, 255),
                1,
                cv2.LINE_AA
            )

            cv2.imshow('OpenCV Feed', image)

            # Extract 126 keypoints
            keypoints = extract_keypoints(results)

            print('Keypoints shape:', keypoints.shape)

            # Save keypoints
            npy_path = os.path.join(
                DATA_PATH,
                action,
                str(sequence),
                '29.npy'
            )

            np.save(npy_path, keypoints)

            cv2.waitKey(100)

    cv2.destroyAllWindows()

print('Data processing completed!')


