import cv2
import os

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Student Name
name = input("Enter Student Name: ")

# Create folder
path = f"students/{name}"

if not os.path.exists(path):
    os.makedirs(path)

# Open webcam
cap = cv2.VideoCapture(0)

count = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Convert to gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    # Draw rectangle around faces
    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Crop face
        face = frame[y:y+h, x:x+w]

        # Save image
        if count < 20:

            file_name = f"{path}/{count}.jpg"

            cv2.imwrite(file_name, face)

            count += 1

    # Show webcam
    cv2.imshow("Face Capture", frame)

    # Quit after 20 images
    if count >= 20:
        break

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"Saved {count} face images for {name}")