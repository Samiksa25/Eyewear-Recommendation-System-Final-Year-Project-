import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import math

# Paths to your dataset folders
train_dir = "dataset/training_set"
test_dir = "dataset/testing_set"

# Output CSV files
train_csv = "train_features_enriched.csv"
test_csv = "test_features_enriched.csv"

# Setup Mediapipe Face Mesh
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=True)

def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_angle(p1, p2, p3):
    """Calculate angle at p2 formed by p1-p2-p3"""
    a = np.array(p1) - np.array(p2)
    b = np.array(p3) - np.array(p2)
    cos_angle = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle)

def process_folder(folder_path, csv_file):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write header
        writer.writerow([
            "width_ratio", "jaw_ratio", "cheek_ratio", "forehead_jaw_ratio",
            "chin_forehead_ratio", "cheek_jaw_ratio", "forehead_cheek_ratio",
            "jaw_angle", "symmetry_score", "face_shape"
        ])

        # Loop through face shape folders
        for face_shape in os.listdir(folder_path):
            shape_folder = os.path.join(folder_path, face_shape)
            if not os.path.isdir(shape_folder):
                continue

            print(f"Processing {face_shape}...")

            # Process each image
            for img_name in os.listdir(shape_folder):
                img_path = os.path.join(shape_folder, img_name)
                image = cv2.imread(img_path)

                if image is None:
                    print(f"Failed to load {img_path}")
                    continue

                h, w, _ = image.shape
                results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                if not results.multi_face_landmarks:
                    print(f"No face detected in {img_name}")
                    continue

                landmarks = results.multi_face_landmarks[0].landmark
                points = [(lm.x * w, lm.y * h) for lm in landmarks]

                # Key landmarks
                jaw_left, jaw_right = points[234], points[454]
                chin = points[152]
                forehead = points[10]
                cheek_left, cheek_right = points[93], points[323]

                # Measurements
                face_width = calculate_distance(jaw_left, jaw_right)
                face_height = calculate_distance(forehead, chin)
                jaw_width = calculate_distance(points[172], points[397])
                cheek_width = calculate_distance(cheek_left, cheek_right)
                forehead_width = calculate_distance(points[71], points[301])
                chin_width = calculate_distance(points[199], points[429])  # chin sides

                # Avoid division by zero
                if face_height == 0 or face_width == 0 or jaw_width == 0 or cheek_width == 0 or chin_width == 0:
                    print(f"Invalid measurements in {img_name}")
                    continue

                # Ratios (existing)
                width_ratio = face_width / face_height
                jaw_ratio = jaw_width / face_width
                cheek_ratio = cheek_width / face_width
                forehead_jaw_ratio = forehead_width / jaw_width

                # New enriched features
                chin_forehead_ratio = face_height / chin_width
                cheek_jaw_ratio = cheek_width / jaw_width
                forehead_cheek_ratio = forehead_width / cheek_width

                # Jaw angle (between jaw_left - chin - jaw_right)
                jaw_angle = calculate_angle(jaw_left, chin, jaw_right)

                # Symmetry (difference between left and right cheek distance to face center)
                face_center_x = (jaw_left[0] + jaw_right[0]) / 2
                symmetry_score = abs((cheek_left[0] - face_center_x) - (face_center_x - cheek_right[0])) / face_width

                # Write to CSV
                writer.writerow([
                    width_ratio, jaw_ratio, cheek_ratio, forehead_jaw_ratio,
                    chin_forehead_ratio, cheek_jaw_ratio, forehead_cheek_ratio,
                    jaw_angle, symmetry_score, face_shape.lower()
                ])

# Process training set
print("Starting to process training set...")
process_folder(train_dir, train_csv)
print("Training dataset saved to", train_csv)

# Process testing set
print("Starting to process testing set...")
process_folder(test_dir, test_csv)
print("Testing dataset saved to", test_csv)

print("✅ Dataset creation completed with enriched features!")
