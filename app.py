"""
Customer Satisfaction Prediction Flask Application
"""

from flask import Flask, render_template, request, jsonify, redirect
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Load model and preprocessor
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'satisfaction_model.pkl')
SCALER_PATH = os.path.join(os.path.dirname(__file__), 'scaler.pkl')
FEATURE_NAMES_PATH = os.path.join(os.path.dirname(__file__), 'feature_names.pkl')

print(f"Current working directory: {os.getcwd()}")
print(f"Script directory: {os.path.dirname(__file__)}")
print(f"Looking for model at: {MODEL_PATH}")

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"Warning: Model file '{MODEL_PATH}' not found. Please run train_model.py first.")
    model = None
    scaler = None
    feature_names = None
else:
    try:
        print("Loading model...")
        model = joblib.load(MODEL_PATH)
        print("Loading scaler...")
        scaler = joblib.load(SCALER_PATH)
        print("Loading feature names...")
        feature_names = joblib.load(FEATURE_NAMES_PATH)
        print("Model and preprocessing objects loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
        scaler = None
        feature_names = None


@app.route('/')
def home():
    """Home page"""
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction page"""
    if request.method == 'POST':
        try:
            # Get form data
            data = {
                'Customer Type': float(request.form.get('Customer Type', 0)),
                'Age': float(request.form.get('Age', 0)),
                'Flight Distance': float(request.form.get('Flight Distance', 0)),
                'Inflight entertainment': float(request.form.get('Inflight entertainment', 0)),
                'Baggage handling': float(request.form.get('Baggage handling', 0)),
                'Cleanliness': float(request.form.get('Cleanliness', 0)),
                'Departure Delay in Minutes': float(request.form.get('Departure Delay in Minutes', 0)),
                'Arrival Delay in Minutes': float(request.form.get('Arrival Delay in Minutes', 0))
            }
            
            # Validate model is loaded
            if model is None:
                return render_template('predict.html', 
                                     error='Model not available. Please ensure the model is trained.',
                                     input_data=data)
            
            # Create DataFrame with correct feature order
            input_df = pd.DataFrame([data], columns=feature_names)
            
            # Scale input
            input_scaled = scaler.transform(input_df)
            
            # Make prediction
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            # Determine result
            satisfaction = "Satisfied ✓" if prediction == 1 else "Unsatisfied ✗"
            confidence = max(probability) * 100
            
            return render_template('predict.html',
                                 prediction=satisfaction,
                                 confidence=f"{confidence:.2f}",
                                 input_data=data,
                                 show_result=True)
        
        except Exception as e:
            return render_template('predict.html',
                                 error=f'Error during prediction: {str(e)}',
                                 input_data=request.form.to_dict())
    
    return render_template('predict.html',
                           input_data={},
                           error=None,
                           prediction=None,
                           confidence=None,
                           show_result=False)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    try:
        data = request.get_json()
        
        if model is None:
            return jsonify({'error': 'Model not available'}), 500
        
        # Create DataFrame
        input_df = pd.DataFrame([data], columns=feature_names)
        
        # Scale and predict
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        return jsonify({
            'prediction': int(prediction),
            'satisfaction': 'Satisfied' if prediction == 1 else 'Unsatisfied',
            'confidence': float(max(probability)),
            'unsatisfied_probability': float(probability[0]),
            'satisfied_probability': float(probability[1])
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')


@app.route('/dashboard')
def dashboard():
    """Dashboard with model information"""
    try:
        info = {}
        if os.path.exists('model_info.txt'):
            with open('model_info.txt', 'r') as f:
                for line in f:
                    key, value = line.strip().split(': ', 1)
                    info[key] = value
        return render_template('dashboard.html', model_info=info)
    except Exception as e:
        return render_template('dashboard.html', error=str(e))


@app.route('/results')
def results():
    """Results page"""
    return render_template('results.html')


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', error_code=404, 
                         message='Page not found'), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template('error.html', error_code=500,
                         message='Internal server error'), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Customer Satisfaction Prediction Application")
    print("="*60)
    print("Starting Flask server...")
    print("Visit http://localhost:5000 to access the application")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
