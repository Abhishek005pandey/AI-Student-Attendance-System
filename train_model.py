import cv2
import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pickle

# Data lists
faces = []
labels = []

# Students folder
students_path = "students"

# Read images
for student_name in os.listdir(students_path):

    student_folder = os.path.join(students_path, student_name)

    for image_name in os.listdir(student_folder):

        image_path = os.path.join(student_folder, image_name)

        # Read image
        img = cv2.imread(image_path)

        if img is None:
            continue

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Resize image
        resized_face = cv2.resize(gray, (100, 100))

        # Flatten image
        flattened = resized_face.flatten()

        # Store data
        faces.append(flattened)
        labels.append(student_name)

# Convert to numpy arrays
faces = np.array(faces)
labels = np.array(labels)

# Check data
print("Faces shape:", faces.shape)
print("Labels shape:", labels.shape)

# Train KNN model
model = KNeighborsClassifier(n_neighbors=3)

model.fit(faces, labels)

# Save model
with open("face_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully!")