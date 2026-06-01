# Titanic Survival Prediction System — Feature Checklist

All features below are implemented in this web application.

## Core Passenger Features
- [x] Passenger ID
- [x] Passenger Name
- [x] Gender
- [x] Age
- [x] Passenger Class (Pclass)
- [x] Ticket Number
- [x] Fare Amount
- [x] Cabin Number
- [x] Embarkation Port
- [x] SibSp / Parch (family aboard)

## Feature Engineering
- [x] Family Size Calculation
- [x] Is Alone Detection
- [x] Passenger Title Extraction
- [x] Has Cabin Feature
- [x] Deck Extraction from Cabin
- [x] Fare Per Person
- [x] Age Group Categorization
- [x] Ticket Group Size
- [x] Family Type Classification

## Data Preprocessing
- [x] Missing Value Handling
- [x] Data Cleaning
- [x] Categorical Encoding
- [x] Feature Scaling (StandardScaler)
- [x] Outlier Detection (IQR)
- [x] Data Validation
- [x] Duplicate Record Removal

## Machine Learning
- [x] Logistic Regression
- [x] Decision Tree
- [x] Random Forest
- [x] Support Vector Machine (SVM)
- [x] Model Training (`train_model.py` + Admin retrain)
- [x] Model Testing
- [x] Cross Validation
- [x] Hyperparameter Tuning (GridSearchCV)
- [x] Model Saving & Loading (`model_assets.json`)

## Prediction
- [x] Survival Prediction
- [x] Survival Probability Score
- [x] Batch Prediction (CSV)
- [x] Real-Time Prediction
- [x] Confidence Score Display
- [x] Prediction History (MongoDB)

## Visualization
- [x] Survival by Gender
- [x] Survival by Class & Gender
- [x] Survival by Age Group
- [x] Fare Distribution
- [x] Embarkation Port Analysis
- [x] Family Size vs Survival
- [x] Class Distribution
- [x] Age Distribution
- [x] Correlation Heatmap
- [x] Feature Importance
- [x] ROC Curve
- [x] Precision-Recall Curve

## Performance Evaluation
- [x] Accuracy
- [x] Precision
- [x] Recall
- [x] F1-Score
- [x] Confusion Matrix
- [x] Classification Report (Model Lab)
- [x] ROC-AUC
- [x] Cross Validation Score

## Dashboard
- [x] Interactive Dashboard
- [x] Dataset Summary (KPIs)
- [x] Data Statistics Panel
- [x] Model Performance Dashboard
- [x] Prediction Dashboard
- [x] Visual Analytics Dashboard

## Reports
- [x] Download Prediction Results (CSV)
- [x] Export CSV Reports
- [x] Generate PDF Reports
- [x] Model Performance Report
- [x] Data Analysis Report
- [x] Visualization Export (PNG)

## Advanced
- [x] Explainable AI (feature contributions)
- [x] Feature Importance Ranking
- [x] Survival Factor Analysis
- [x] Passenger Risk Assessment
- [x] Automated Feature Engineering (live panel)
- [x] Multiple Model Comparison (Model Lab)
- [x] Best Model Selection (by AUC)
- [x] Ensemble Learning

## Admin
- [x] Dataset Upload
- [x] Dataset Management
- [x] User Management
- [x] Model Management / Retraining
- [x] Training Configuration
- [x] System Logs
- [x] Backup and Restore

## Project Modules (System Modules tab)
- [x] Data Collection
- [x] Data Preprocessing
- [x] Feature Engineering
- [x] Model Training
- [x] Prediction
- [x] Evaluation
- [x] Visualization
- [x] Report Generation
- [x] Administration
