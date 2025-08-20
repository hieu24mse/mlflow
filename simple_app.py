from flask import Flask, request, render_template, jsonify
import numpy as np
import pandas as pd
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_generator import generate_classification_data

import joblib

app = Flask(__name__)

class SimpleModelPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_info = None
        self.train_simple_model()
    
    def train_simple_model(self):
        """
        Train a simple model for demonstration
        """
        print("Training a simple model...")
        
        # Generate data
        X_train, X_test, y_train, y_test = generate_classification_data(
            n_samples=1000, 
            n_features=20, 
            n_informative=10
        )
        
        # Train Random Forest (typically performs well)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        
        self.model_info = {
            'model_name': 'SimpleRandomForest',
            'version': '1.0',
            'model_type': 'Random Forest',
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'n_features': X_train.shape[1]
        }
        
        print(f"✓ Model trained successfully!")
        print(f"Accuracy: {self.model_info['accuracy']:.4f}")
        print(f"F1-Score: {self.model_info['f1_score']:.4f}")
    
    def predict(self, features):
        """
        Make prediction using the loaded model
        """
        if self.model is None:
            return None, "Model not loaded"
        
        try:
            # Convert to numpy array if needed
            if isinstance(features, list):
                features = np.array(features).reshape(1, -1)
            elif len(features.shape) == 1:
                features = features.reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            prediction_proba = None
            
            # Get prediction probabilities
            if hasattr(self.model, 'predict_proba'):
                prediction_proba = self.model.predict_proba(features)[0]
            
            return {
                'prediction': int(prediction),
                'prediction_proba': prediction_proba.tolist() if prediction_proba is not None else None
            }, None
            
        except Exception as e:
            return None, f"Prediction error: {str(e)}"

# Initialize the model predictor
predictor = SimpleModelPredictor()

@app.route('/')
def home():
    """
    Home page with model information and prediction form
    """
    return render_template('index.html', model_info=predictor.model_info)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make prediction endpoint
    """
    try:
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': 'No features provided'}), 400
        
        features = data['features']
        
        # Validate features
        if not isinstance(features, list):
            return jsonify({'error': 'Features must be a list'}), 400
        
        if len(features) == 0:
            return jsonify({'error': 'Features list cannot be empty'}), 400
        
        # Check if we have the right number of features
        if len(features) != predictor.model_info['n_features']:
            return jsonify({
                'error': f'Expected {predictor.model_info["n_features"]} features, got {len(features)}'
            }), 400
        
        # Make prediction
        result, error = predictor.predict(features)
        
        if error:
            return jsonify({'error': error}), 500
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_form', methods=['POST'])
def predict_form():
    """
    Handle form-based prediction
    """
    try:
        # Get features from form
        features = []
        feature_count = 0
        
        # Count how many features were submitted
        while f'feature_{feature_count}' in request.form:
            features.append(float(request.form[f'feature_{feature_count}']))
            feature_count += 1
        
        if len(features) == 0:
            return render_template('index.html', 
                                 model_info=predictor.model_info,
                                 error="No features provided")
        
        # Check if we have the right number of features
        if len(features) != predictor.model_info['n_features']:
            return render_template('index.html', 
                                 model_info=predictor.model_info,
                                 error=f"Expected {predictor.model_info['n_features']} features, got {len(features)}")
        
        # Make prediction
        result, error = predictor.predict(features)
        
        if error:
            return render_template('index.html', 
                                 model_info=predictor.model_info,
                                 error=error)
        
        return render_template('index.html', 
                             model_info=predictor.model_info,
                             prediction_result=result,
                             input_features=features)
        
    except Exception as e:
        return render_template('index.html', 
                             model_info=predictor.model_info,
                             error=str(e))

@app.route('/generate_sample')
def generate_sample():
    """
    Generate sample data for testing
    """
    try:
        # Generate a small sample dataset with the right number of features
        n_features = predictor.model_info['n_features']
        X_train, _, _, _ = generate_classification_data(
            n_samples=10, 
            n_features=n_features, 
            n_informative=min(10, n_features//2)
        )
        
        # Return a random sample
        sample_idx = np.random.randint(0, X_train.shape[0])
        sample_features = X_train[sample_idx].tolist()
        
        return jsonify({
            'features': sample_features,
            'feature_count': len(sample_features)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    """
    Return model information
    """
    if predictor.model_info:
        return jsonify(predictor.model_info)
    else:
        return jsonify({'error': 'Model information not available'}), 404

@app.route('/health')
def health():
    """
    Health check endpoint
    """
    is_healthy = predictor.model is not None
    status = 'healthy' if is_healthy else 'unhealthy'
    
    return jsonify({
        'status': status,
        'model_loaded': is_healthy,
        'model_info': predictor.model_info if is_healthy else None
    }), 200 if is_healthy else 503

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Starting Simple MLOps Classification Web App...")
    print("="*60)
    print(f"Model loaded: {'✓' if predictor.model else '✗'}")
    if predictor.model_info:
        print(f"Model type: {predictor.model_info['model_type']}")
        print(f"F1-Score: {predictor.model_info['f1_score']:.4f}")
        print(f"Features expected: {predictor.model_info['n_features']}")
    print("="*60)
    print("Access the app at: http://localhost:5001")
    print("Press Ctrl+C to stop")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5001) 