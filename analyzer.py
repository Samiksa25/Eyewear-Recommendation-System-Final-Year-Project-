import cv2
import numpy as np
import mediapipe as mp
import joblib
import logging
import pandas as pd
from typing import Dict, Optional

class FaceAnalyzer:
    def __init__(self):
        """Initialize MediaPipe face detection, mesh, and models"""
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

        # Load trained face shape model + scaler
        self.face_shape_model = joblib.load("face_shape_model.pkl")
        self.scaler = joblib.load("scaler.pkl")

        # Load skin tone CSV separately
        try:
            self.skin_tone_df = pd.read_csv("train_skin_tone.csv")  # or test_skin_tone.csv
            logging.info(f"Loaded skin tone CSV with {len(self.skin_tone_df)} records")
        except Exception as e:
            logging.error(f"Error loading skin tone CSV: {e}")
            self.skin_tone_df = pd.DataFrame(columns=['image_name', 'skin_tone'])
    
    def analyze_face(self, image: np.ndarray, image_name: str = None) -> Optional[Dict]:
        """
        Analyze face to detect face shape and skin tone
        image_name (optional): fetch skin tone from CSV
        """
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Face detection
            face_results = self.face_detection.process(rgb_image)
            if not face_results.detections:
                logging.warning("No face detected in image")
                return None
            
            # Face mesh
            mesh_results = self.face_mesh.process(rgb_image)
            if not mesh_results.multi_face_landmarks:
                logging.warning("No face landmarks detected")
                return None
            
            landmarks = mesh_results.multi_face_landmarks[0]
            
            # Face shape
            face_shape = self._detect_face_shape(landmarks, rgb_image.shape)
            
            # Skin tone (CSV first, fallback auto)
            if image_name:
                skin_tone = self.get_skin_tone_from_csv(image_name)
            else:
                skin_tone = self._detect_skin_tone(rgb_image, face_results.detections[0])
            
            # Age group (simplified)
            age_group = self._estimate_age_group(landmarks, rgb_image.shape)
            
            return {
                'face_shape': face_shape,
                'skin_tone': skin_tone,
                'age_group': age_group,
                'gender': 'unisex'
            }
            
        except Exception as e:
            logging.error(f"Error analyzing face: {e}")
            return None
    
    def _detect_face_shape(self, landmarks, image_shape) -> str:
        """Face shape detection using trained ML model (9 features)"""
        try:
            h, w = image_shape[:2]
            def to_xy(landmark):
                return np.array([landmark.x * w, landmark.y * h])

            # Key landmarks for 9 features
            points = {
                'forehead': to_xy(landmarks.landmark[10]),
                'chin': to_xy(landmarks.landmark[152]),
                'left_cheek': to_xy(landmarks.landmark[234]),
                'right_cheek': to_xy(landmarks.landmark[454]),
                'left_jaw': to_xy(landmarks.landmark[58]),
                'right_jaw': to_xy(landmarks.landmark[288]),
                'nose_tip': to_xy(landmarks.landmark[1]),
                'left_eye_outer': to_xy(landmarks.landmark[33]),
                'right_eye_outer': to_xy(landmarks.landmark[263])
            }

            # Distances for features
            face_height = np.linalg.norm(points['forehead'] - points['chin'])
            cheekbone_width = np.linalg.norm(points['left_cheek'] - points['right_cheek'])
            jaw_width = np.linalg.norm(points['left_jaw'] - points['right_jaw'])
            forehead_width = np.linalg.norm(points['left_eye_outer'] - points['right_eye_outer'])
            nose_to_chin = np.linalg.norm(points['nose_tip'] - points['chin'])
            left_cheek_to_jaw = np.linalg.norm(points['left_cheek'] - points['left_jaw'])
            right_cheek_to_jaw = np.linalg.norm(points['right_cheek'] - points['right_jaw'])
            forehead_to_jaw = np.linalg.norm(points['forehead'] - points['left_jaw'])
            nose_width = np.linalg.norm(points['left_eye_outer'] - points['right_eye_outer'])  # simplified

            features = np.array([
                face_height, cheekbone_width, jaw_width, forehead_width,
                nose_to_chin, left_cheek_to_jaw, right_cheek_to_jaw,
                forehead_to_jaw, nose_width
            ]).reshape(1, -1)

            # Scale + predict
            features = self.scaler.transform(features)
            prediction = self.face_shape_model.predict(features)[0]
            return prediction

        except Exception as e:
            logging.error(f"Error detecting face shape: {e}")
            return "oval"  # fallback

    def _detect_skin_tone(self, image: np.ndarray, detection) -> str:
        """Automatic skin tone detection"""
        try:
            h, w = image.shape[:2]
            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)
            
            face_region = image[y:y+height, x:x+width]
            if face_region.size == 0:
                return 'medium'
            
            lab_image = cv2.cvtColor(face_region, cv2.COLOR_RGB2LAB)
            l_mean = np.mean(lab_image[:, :, 0])
            
            if l_mean > 170:
                return 'fair'
            elif l_mean > 140:
                return 'light'
            elif l_mean > 110:
                return 'medium'
            elif l_mean > 80:
                return 'olive'
            else:
                return 'dark'
        except Exception as e:
            logging.error(f"Error detecting skin tone: {e}")
            return 'medium'
    
    def get_skin_tone_from_csv(self, image_name: str) -> str:
        """Fetch skin tone from CSV if exists"""
        try:
            row = self.skin_tone_df[self.skin_tone_df['image_name'] == image_name]
            if not row.empty:
                return row.iloc[0]['skin_tone']
            else:
                return 'medium'  # fallback
        except:
            return 'medium'

    def _estimate_age_group(self, landmarks, image_shape) -> str:
        """Simplified age group"""
        return 'adult'
