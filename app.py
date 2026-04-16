import os
import logging
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import pandas as pd
import numpy as np
from analyzer import FaceAnalyzer
import base64
from io import BytesIO
from PIL import Image
import cv2

# Configure logging
logging.basicConfig(level=logging.DEBUG)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "eyewear_recommendation_secret_key")

# Initialize face analyzer (9-feature model)
face_analyzer = FaceAnalyzer()

# Load eyewear dataset
try:
    eyewear_df = pd.read_csv("eyewear_dataset_fixed.csv")
    logging.info(f"Loaded eyewear dataset with {len(eyewear_df)} records")
except Exception as e:
    logging.error(f"Error loading dataset: {e}")
    eyewear_df = pd.DataFrame()

# Load skin tone CSV
try:
    skin_tone_df = pd.read_csv("train_skin_tone.csv")
    logging.info(f"Loaded skin tone CSV with {len(skin_tone_df)} records")
except Exception as e:
    logging.error(f"Error loading skin tone CSV: {e}")
    skin_tone_df = pd.DataFrame()

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_photo():
    try:
        if 'photo' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['photo']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        gender = request.form.get('gender', 'unisex')
        age_group = request.form.get('age', 'adult')
        
        image_bytes = file.read()
        image = Image.open(BytesIO(image_bytes))
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Skin tone CSV first
        skin_tone = 'Unknown'
        if not skin_tone_df.empty and file.filename in skin_tone_df['image_name'].values:
            skin_tone = skin_tone_df.loc[skin_tone_df['image_name'] == file.filename, 'skin_tone'].values[0]
        
        # Analyze face (with filename for skin tone CSV lookup)
        analysis_result = face_analyzer.analyze_face(image_cv, image_name=file.filename)
        if not analysis_result:
            return jsonify({'error': 'No face detected in the uploaded image'}), 400
        
        if skin_tone != 'Unknown':
            analysis_result['skin_tone'] = skin_tone
        
        session['face_shape'] = analysis_result['face_shape']
        session['skin_tone'] = analysis_result['skin_tone']
        session['age_group'] = age_group
        session['gender'] = gender
        
        recommendations = get_recommendations(
            analysis_result['face_shape'],
            analysis_result['skin_tone'],
            age_group,
            gender
        )
        session['recommendations'] = recommendations
        
        return jsonify({'success': True, 'redirect': url_for('results')})
        
    except Exception as e:
        logging.error(f"Error processing uploaded image: {e}")
        return jsonify({'error': 'Error processing uploaded image'}), 500

@app.route('/capture', methods=['POST'])
def capture_photo():
    try:
        if not request.json:
            return jsonify({'error': 'No JSON data received'}), 400
        image_data = request.json.get('image')
        gender = request.json.get('gender', 'unisex')
        age_group = request.json.get('age', 'adult')
        
        if not image_data:
            return jsonify({'error': 'No image data received'}), 400
        
        image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        analysis_result = face_analyzer.analyze_face(image_cv)
        if not analysis_result:
            return jsonify({'error': 'No face detected in the image'}), 400
        
        session['face_shape'] = analysis_result['face_shape']
        session['skin_tone'] = analysis_result['skin_tone']
        session['age_group'] = age_group
        session['gender'] = gender
        
        recommendations = get_recommendations(
            analysis_result['face_shape'],
            analysis_result['skin_tone'],
            age_group,
            gender
        )
        session['recommendations'] = recommendations
        
        return jsonify({'success': True, 'redirect': url_for('results')})
        
    except Exception as e:
        logging.error(f"Error processing image: {e}")
        return jsonify({'error': 'Error processing image'}), 500

@app.route('/results')
def results():
    face_shape = session.get('face_shape', 'Unknown')
    skin_tone = session.get('skin_tone', 'Unknown')
    recommendations = session.get('recommendations', [])
    
    logging.debug(f"Final Analysis → Face Shape: {face_shape}, Skin Tone: {skin_tone}, Recommendations: {len(recommendations)}")
    return render_template('results.html', 
                         face_shape=face_shape, 
                         skin_tone=skin_tone, 
                         recommendations=recommendations)

def get_recommendations(face_shape, skin_tone, age_group='adult', gender='unisex', limit=9):
    try:
        if eyewear_df.empty:
            return []
        
        df = eyewear_df.copy()
        df['score'] = 0
        
        # Face shape scoring
        if face_shape and face_shape != 'Unknown':
            face_shape_map = {
                'oval': ['rectangular', 'aviator', 'cat_eye'],
                'round': ['rectangular', 'aviator'],
                'square': ['round', 'cat_eye', 'aviator'],
                'heart': ['aviator', 'round', 'cat_eye'],
                'long': ['round', 'cat_eye'],
                'diamond': ['oval', 'cat_eye', 'aviator']
            }
            if face_shape.lower() in face_shape_map:
                for shape in face_shape_map[face_shape.lower()]:
                    df.loc[df['frame_shape'].str.lower() == shape, 'score'] += 10
        
        # Skin tone scoring
        if skin_tone and skin_tone != 'Unknown':
            skin_tone_map = {
                'light': ['silver', 'black', 'blue', 'purple'],
                'medium': ['brown', 'gold', 'green', 'burgundy'],
                'dark': ['gold', 'brown', 'red', 'orange'],
                'fair': ['silver', 'black', 'blue', 'purple'],
                'olive': ['brown', 'gold', 'green', 'burgundy']
            }
            if skin_tone.lower() in skin_tone_map:
                for color in skin_tone_map[skin_tone.lower()]:
                    df.loc[df['frame_color'].str.lower().str.contains(color, na=False), 'score'] += 5
        
        # Age group scoring
        if age_group:
            if age_group.lower() == 'young':
                df.loc[df['frame_style'].str.lower().str.contains('trendy|modern|stylish', na=False), 'score'] += 3
            elif age_group.lower() == 'senior':
                df.loc[df['frame_style'].str.lower().str.contains('classic|traditional', na=False), 'score'] += 3
        
        # Gender scoring
        if gender and gender.lower() != 'unisex':
            df.loc[df['gender'].str.lower() == gender.lower(), 'score'] += 2
            df.loc[df['gender'].str.lower() == 'unisex', 'score'] += 1
        
        top_recommendations = (
            df.sort_values(by="score", ascending=False)
             .drop_duplicates(subset=['image_path'])
              .head(limit)
        )
        recommendations = []
        for _, row in top_recommendations.iterrows():
            recommendations.append({
                'frame_style': row['frame_style'],
                'frame_type': row['frame_type'],
                'frame_shape': row['frame_shape'],
                'frame_color': row['frame_color'],
                'image_path': row['image_path'],
                'score': row['score']
            })
        return recommendations

    except Exception as e:
        logging.error(f"Error getting recommendations: {e}")
        return []

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
