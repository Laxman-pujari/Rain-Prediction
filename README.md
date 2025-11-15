# Rain Prediction - Australia Weather Forecasting

A machine learning web application that predicts next-day rainfall across Australian locations using the CatBoost model trained on the Australian Weather dataset. The app features a responsive web interface with real-time weather auto-fill via Open-Meteo API and mobile-optimized design.

**Key Features:**
- 🌦️ Accurate next-day rainfall prediction powered by CatBoost (89% AUC/ROC score)
- 📱 Fully responsive design (mobile, tablet, desktop)
- 🌍 Auto-fill weather data from 50+ Australian locations
- ✅ Robust form validation with helpful error messages
- 🎨 Modern, clean UI with smooth navigation
- 🔌 Live weather API integration (Open-Meteo)

# Testing values

# Rainy Day: 
![Predictor Values for Rainy Day](githubimgs/predictor.png)
# Sunny Day:
![Predictor Values for Sunny Day](githubimgs/predictor1.png)

# Tech Stack

| Component | Technology |
|-----------|-----------|
| **Frontend** | HTML5, CSS3, Bootstrap 5, JavaScript |
| **Backend** | Python, Flask, Flask-CORS |
| **ML Model** | CatBoost |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **APIs** | Open-Meteo (Real-time weather) |
| **Deployment** | Gunicorn, Procfile-ready |
| **Dev Tools** | Jupyter Notebook, PyCharm |

# Quick Start - Local Setup

**Prerequisites:** Python 3.8+, pip, git

**Installation & Running:**
```bash
# 1. Clone the repository
git clone <your-repo-url>
cd Rain-Prediction-main

# 2. Create virtual environment
python -m venv myenv

# 3. Activate virtual environment
# Windows:
myenv\Scripts\activate
# macOS/Linux:
source myenv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run the Flask app
python app.py

# 6. Open browser and go to:
# http://localhost:5000
```

**App will be running on:** http://127.0.0.1:5000


# Workflow

# Data Collection: 
[Rainfall Prediction in Australia dataset](https://www.kaggle.com/jsphyg/weather-dataset-rattle-package) from Kaggle
# Data Preprocessing: 
* Missing Values Handled by Random Sample imputation to maintain the variance
* Categorical Values like location, wind direction are handled by using Target guided encoding
* Outliers are handled using IQR and boxplot
* Feature Selection and was done but didnt perform well it can be seen in testing_notebook/Prediction.ipynb
* Feature Scaling didnt give a lot of difference it also can be seen in testing_notebook/RainPrediction1.ipynb
* Imbalanced Dataset was handled using SMOTE
# Model Creation:
* Different types of models were tried like catboost, random forest, logistic regression, xgboost, support vector machines, knn, naive bayes.
* Out of these catboost, random forest and support vector machines were top 3
* The conclusion were made using classification metrics. roc curve and auc score
# Easy Deployment

Deploy in minutes using any of these free platforms:

### **Option 1: Render (Recommended)**
1. Push code to GitHub
2. Connect repository at https://render.com
3. Auto-deploys on every push

### **Option 2: Railway**
1. Go to https://railway.app
2. Connect GitHub → Auto-deploys
3. Free and instant

### **Option 3: Heroku**
```bash
heroku login
heroku create your-app-name
git push heroku main
```

### **Option 4: PythonAnywhere**
Upload code to https://www.pythonanywhere.com and configure Flask app

# Features Overview

## **Home Page**
- Clean, responsive navbar with all navigation options visible on all devices
- Hero section with call-to-action button
- About section explaining the app
- Dashboard section with visualizations

## **Predictor Page**
- **Auto-fill Feature:** Select city and date → auto-populate weather data
- **Manual Input:** Enter 23 weather parameters for prediction
- **Smart Validation:** User-friendly error messages for missing/invalid fields
- **Mobile Optimized:** Form adapts seamlessly to all screen sizes
- **Real-time Results:** Instant sunny/rainy day prediction with dates

## **Form Fields**
- Temperature (Min/Max, 9am, 3pm)
- Rainfall, Evaporation, Sunshine
- Wind data (Speed, Direction, Gust)
- Humidity, Pressure, Cloud cover
- Location selection (50+ Australian cities)
- Rain Today indicator



 






