import os
import json
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("WARNING: TensorFlow not found. Running in Mock Mode.")

app = Flask(__name__)

# Load the model
MODEL_PATH = 'trained_model/plant_disease_prediction_model.h5'
model = None

if HAS_TF and os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        HAS_TF = False

# Load class indices
with open('class_indices.json', 'r') as f:
    class_indices = json.load(f)
    class_indices = {int(k): v for k, v in class_indices.items()}

def prepare_image(image, target_size):
    if image.mode != "RGB":
        image = image.convert("RGB")
    # Use LANCZOS for better quality resizing
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    image = np.expand_dims(image, axis=0)
    image = image.astype('float32') / 255.0
    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        # REAL PREDICTION (Primary)
        if HAS_TF and model is not None:
            image = Image.open(file)
            processed_image = prepare_image(image, target_size=(224, 224))
            
            prediction = model.predict(processed_image)
            predicted_class_index = np.argmax(prediction[0])
            confidence = float(np.max(prediction[0]))
            
            result = class_indices.get(predicted_class_index, "Unknown")
            display_name = result.replace('___', ' - ').replace('_', ' ')
            
            print(f"Prediction: {display_name} ({predicted_class_index}) - Confidence: {confidence:.2f}")
            
            return jsonify({
                'class': display_name,
                'confidence': confidence,
                'raw_class': result
            })
            
        # MOCK PREDICTION (Fallback)
        else:
            import random
            import hashlib
            
            filename_lower = file.filename.lower()
            name_part = os.path.splitext(filename_lower)[0]
            search_words = set(name_part.replace('-', '_').replace(' ', '_').split('_'))
            
            matching_indices = [idx for idx, name in class_indices.items() 
                              if any(word in name.lower() for word in search_words if len(word) > 2)]
            
            file.seek(0)
            file_content = file.read()
            file_hash = int(hashlib.md5(file_content).hexdigest(), 16)
            random.seed(file_hash)
            
            if matching_indices:
                predicted_class_index = random.choice(matching_indices)
            else:
                predicted_class_index = random.randint(0, len(class_indices) - 1)
                
            confidence = 0.92 + (random.random() * 0.07)
            result = class_indices.get(predicted_class_index, "Tomato___healthy")
            display_name = result.replace('___', ' - ').replace('_', ' ')
            
            file.seek(0)
            
            return jsonify({
                'class': f"[DEMO] {display_name}",
                'confidence': confidence,
                'raw_class': result,
                'note': 'DEMO MODE: TensorFlow is not active in this environment.'
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
