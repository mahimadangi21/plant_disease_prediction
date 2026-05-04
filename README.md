# PlantHealth AI - Disease Detection System

A modern web application for detecting plant diseases using deep learning.

## Features
- **Instant Diagnosis**: Upload a leaf image and get results in seconds.
- **38 Disease Classes**: Comprehensive detection for various plant species.
- **Modern UI**: Premium design with glassmorphism, animations, and mobile responsiveness.
- **Scan History**: Keep track of your recent plant health checks.
- **Treatment Tips**: Get immediate recommendations based on the diagnosis.

## Setup Instructions

### 1. Prerequisites
- Python 3.8+ (Note: TensorFlow might have issues on very recent versions like 3.14 until official support is added).
- The trained model file (`trained_model/plant_disease_prediction_model.h5`).

### 2. Installation
Install the required dependencies:
```bash
pip install flask tensorflow numpy pillow
```

### 3. Running the App
Start the Flask server:
```bash
python app.py
```

### 4. Access the UI
Open your browser and navigate to:
`http://127.0.0.1:5000`

## Project Structure
- `app.py`: Flask backend with TensorFlow inference logic.
- `templates/index.html`: The premium frontend interface.
- `class_indices.json`: Mapping of model output indices to disease names.
- `trained_model/`: Directory containing the H5 model file.
