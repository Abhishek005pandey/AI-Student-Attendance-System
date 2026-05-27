import cv2
import numpy as np
import pickle
import pandas as pd
from datetime import datetime
import os

# Load trained model
with open("face_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Attendance list
attendance_marked = []

# Create attendance folder if not exists
if not os.path.exists("attendance"):
    os.makedirs("attendance")

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    # Process each face
    for (x, y, w, h) in faces:

        # Crop face
        face = gray[y:y+h, x:x+w]

        # Resize
        face = cv2.resize(face, (100, 100))

        # Flatten
        face_flatten = face.flatten().reshape(1, -1)

        # Predict student
        prediction = model.predict(face_flatten)

        student_name = prediction[0]

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Display name
        cv2.putText(
            frame,
            student_name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        # Mark attendance only once
        if student_name not in attendance_marked:

            attendance_marked.append(student_name)

            now = datetime.now()

            date_time = now.strftime("%Y-%m-%d %H:%M:%S")

            # Create dataframe
            df = pd.DataFrame(
                [[student_name, date_time]],
                columns=["Name", "Time"]
            )

            file_path = "attendance/attendance.csv"

            # Save CSV
            if os.path.exists(file_path):
                df.to_csv(file_path, mode='a', header=False, index=False)
            else:
                df.to_csv(file_path, index=False)

            print(f"Attendance Marked for {student_name}")

    # Show webcam
    cv2.imshow("AI Attendance System", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()