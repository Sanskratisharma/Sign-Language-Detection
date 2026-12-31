
import os
import cv2

# Start video capture
cap = cv2.VideoCapture(0)

# Directory for storing images
directory = 'Image/'

# All 26 alphabets
alphabets = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'

# Create folders if they don't exist
for alphabet in alphabets:
    os.makedirs(directory + alphabet, exist_ok=True)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected!")
        break

    # Get frame dimensions
    row = frame.shape[1]
    col = frame.shape[0]

    # Define ROI size
    roi_width = 500
    roi_height = 500

    # Calculate centre coordinates
    x1 = (row - roi_width) // 2
    y1 = (col - roi_height) // 2

    x2 = x1 + roi_width
    y2 = y1 + roi_height

    # Draw capture area
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )

    # Display instructions
    cv2.putText(
        frame,
        "Press A-Z to capture alphabet | Q to quit",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display camera and ROI
    cv2.imshow('data', frame)

    roi = frame[y1:y2, x1:x2]

    cv2.imshow('ROI', roi)

    interrupt = cv2.waitKey(10) & 0xFF

    # Capture alphabet using keyboard
    if interrupt != 255:

        if interrupt in range(ord('a'), ord('z') + 1):

            alphabet = chr(interrupt).upper()

            # Count existing images
            folder = directory + alphabet

            count = len([
                file for file in os.listdir(folder)
                if file.lower().endswith('.png')
            ])

            # Save image
            image_path = folder + '/' + str(count) + '.png'

            cv2.imwrite(image_path, roi)

            print(
                f"Alphabet {alphabet}: Image {count} captured!"
            )

        # Quit
        elif interrupt == ord('q'):
            break

# Release camera
cap.release()
cv2.destroyAllWindows()

print("Image collection session completed!")


