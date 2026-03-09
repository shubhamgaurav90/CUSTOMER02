# Customer Satisfaction Prediction System

A comprehensive machine learning web application built with Flask to predict airline customer satisfaction based on service quality metrics.

## 🎯 Project Overview

This application uses advanced machine learning models (Random Forest, Gradient Boosting, SVM) to predict whether an airline customer will be satisfied with their service. The system handles class imbalance using SMOTE resampling and achieves high accuracy with proper feature scaling.

## ✨ Features

- **Multiple ML Models**: Ensemble approach with Random Forest, Gradient Boosting, and SVM
- **Smart Data Handling**: SMOTE resampling for balanced class distribution
- **Feature Scaling**: StandardScaler for optimal model performance
- **Real-time Predictions**: Instant predictions with confidence levels
- **Web Interface**: Professional UI built with Flask and Bootstrap 5
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score metrics
- **RESTful API**: JSON endpoint for programmatic predictions

## 📁 Project Structure

```
Customer_prediction/
├── app.py                          # Flask application
├── data_cleaning.py               # Data preprocessing script
├── train_model.py                 # Model training script
├── requirements.txt               # Python dependencies
├── satisfied_customer.csv         # Raw dataset
├── templates/                     # HTML templates
│   ├── base.html                 # Base template with navbar
│   ├── index.html                # Home page
│   ├── predict.html              # Prediction form page
│   ├── dashboard.html            # Model info dashboard
│   ├── about.html                # Project information
│   └── error.html                # Error pages
└── static/                       # Static files (CSS, JS)
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or if you prefer to install individually:

```bash
pip install Flask==2.3.2 Flask-CORS==4.0.0 pandas==1.5.3 numpy==1.24.3 scikit-learn==1.2.2 imbalanced-learn==0.10.1 joblib==1.2.0
```

### 2. Data Cleaning and Preprocessing

Run the data cleaning script to prepare the dataset:

```bash
python data_cleaning.py
```

**Output files:**
- `cleaned_customer.csv` - Cleaned dataset
- `X_train_processed.csv` - Scaled training features
- `X_test_processed.csv` - Scaled test features
- `y_train_processed.csv` - Training labels (post-SMOTE)
- `y_test_processed.csv` - Test labels
- `scaler.pkl` - StandardScaler object
- `feature_names.pkl` - Feature column names

### 3. Train the Model

Train multiple ML models and save the best one:

```bash
python train_model.py
```

**Output files:**
- `satisfaction_model.pkl` - Trained best model
- `model_info.txt` - Model information and metrics

### 4. Run the Flask Application

Start the web server:

```bash
python app.py
```

The application will be available at: **http://localhost:5000**

## 📊 Input Features (8 Attributes)

| Feature | Description | Range |
|---------|-------------|-------|
| **Customer Type** | Type of customer (recurring/one-time) | 0 or 1 |
| **Age** | Customer age | 0-150 |
| **Flight Distance** | Distance in kilometers | Numeric (0+) |
| **Inflight Entertainment** | Service rating | 1-5 |
| **Baggage Handling** | Service rating | 1-5 |
| **Cleanliness** | Aircraft cleanliness rating | 1-5 |
| **Departure Delay** | Minutes delayed | 0+ |
| **Arrival Delay** | Minutes delayed | 0+ |

## 🧠 Machine Learning Pipeline

```
Raw Data
    ↓
[Data Cleaning]
    ├─ Remove duplicates
    ├─ Handle missing values
    └─ Convert to numeric
    ↓
[Exploratory Analysis]
    └─ Check distributions, correlations
    ↓
[Train-Test Split]
    ├─ 80% Training
    └─ 20% Testing
    ↓
[SMOTE Resampling]
    └─ Balance training data
    ↓
[Feature Scaling]
    └─ StandardScaler (-1 to 1 range)
    ↓
[Model Training]
    ├─ Random Forest Classifier
    ├─ Gradient Boosting Classifier
    └─ SVM Classifier
    ↓
[Model Evaluation]
    ├─ Accuracy
    ├─ Precision
    ├─ Recall
    └─ F1-Score
    ↓
[Best Model Selection]
    └─ Save to disk
```

## 🌐 Application Pages

### Home (/)
- Welcome message
- Quick features overview
- Statistics and metrics
- Call-to-action button

### Predict (/predict)
- Interactive prediction form
- 8 input fields for customer data
- Real-time predictions
- Confidence level visualization
- Progress bar for confidence

### Dashboard (/dashboard)
- Model information
- Training metrics
- Feature list
- System status
- Training instructions

### About (/about)
- Project overview
- Key features
- Input features explanation
- ML pipeline description
- Technologies used
- Performance metrics info

## 🔌 API Usage

### Make a Prediction (JSON)

**Endpoint:** `POST /api/predict`

**Request:**
```json
{
  "Customer Type": 1,
  "Age": 25,
  "Flight Distance": 1000,
  "Inflight entertainment": 4,
  "Baggage handling": 5,
  "Cleanliness": 4,
  "Departure Delay in Minutes": 10,
  "Arrival Delay in Minutes": 15
}
```

**Response:**
```json
{
  "prediction": 1,
  "satisfaction": "Satisfied",
  "confidence": 0.92,
  "unsatisfied_probability": 0.08,
  "satisfied_probability": 0.92
}
```

## 📈 Model Performance

The trained models are evaluated using:

- **Accuracy**: Overall correctness of predictions
- **Precision**: Ratio of correct positive predictions
- **Recall**: Ability to identify all positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: True/False Positives/Negatives

Results are displayed in terminal during `train_model.py` execution.

## 🛠️ Technologies Stack

### Backend
- **Python 3.8+**: Programming language
- **Flask**: Web framework
- **scikit-learn**: Machine learning library
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **imbalanced-learn**: SMOTE implementation
- **joblib**: Model serialization

### Frontend
- **HTML5**: Markup
- **Bootstrap 5**: CSS framework
- **CSS3**: Styling
- **JavaScript**: Interactivity
- **Bootstrap Icons**: Icon library

## 📧 Data Processing Details

### Cleaning Steps
1. Remove index columns (Unnamed: 0)
2. Drop rows with missing values
3. Ensure all features are numeric
4. Display basic statistics and distributions

### Preprocessing Steps
1. **Train-Test Split**: 80-20 stratified split
2. **SMOTE Resampling**: Balance training classes
3. **Feature Scaling**: StandardScaler transformation
4. **Save Artifacts**: Scaler and feature names for prediction

## 🔐 Error Handling

The application includes:
- Model validation (checks if model exists)
- Input validation in forms
- Try-catch blocks for predictions
- User-friendly error messages
- 404 and 500 error pages

## 📝 File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Main Flask application with routes |
| `data_cleaning.py` | Data loading, cleaning, preprocessing |
| `train_model.py` | Model training and evaluation |
| `requirements.txt` | Python package dependencies |
| `templates/base.html` | Base HTML template with navbar |
| `templates/index.html` | Home page |
| `templates/predict.html` | Prediction form page |
| `templates/dashboard.html` | Model dashboard |
| `templates/about.html` | About/info page |
| `templates/error.html` | Error pages |

## 🐛 Troubleshooting

### Model Not Found
**Problem:** "Model file 'satisfaction_model.pkl' not found"

**Solution:** Run `python train_model.py` to train the model first

### Port Already in Use
**Problem:** "Address already in use"

**Solution:** Change port in app.py or kill process using port 5000

### Missing Dependencies
**Problem:** ImportError for packages

**Solution:** 
```bash
pip install -r requirements.txt
```

### Data File Not Found
**Problem:** FileNotFoundError for CSV

**Solution:** Ensure `satisfied_customer.csv` is in the same directory as scripts

## 📊 Sample Usage

1. Start the application: `python app.py`
2. Navigate to http://localhost:5000
3. Click "Predict" in the navbar
4. Fill in customer information
5. Click "Predict Satisfaction"
6. View the result with confidence level

## 🎓 Learning Resources

This project demonstrates:
- Data cleaning and preprocessing
- Train-test splitting with stratification
- Handling class imbalance with SMOTE
- Feature scaling with StandardScaler
- Multiple classifier training
- Model evaluation and comparison
- Flask web development
- Bootstrap responsive design
- Model serialization with joblib

## 📄 License

This project is for educational purposes.

## 👨‍💻 Author

Created as a comprehensive machine learning and web development project.

## 📞 Support

For issues or questions:
1. Check the About page for detailed information
2. Review the Dashboard for model status
3. Check console/terminal for error messages
4. Verify all data files are present
5. Ensure all packages are installed correctly

---

**Last Updated:** March 2024  
**Python Version:** 3.8+  
**Status:** Production Ready ✓
