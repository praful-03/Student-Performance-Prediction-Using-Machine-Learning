import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report, ConfusionMatrixDisplay
)

# Set page config
st.set_page_config(page_title="Student Performance Prediction", layout="wide")

# Title
st.title("🎓 Student Performance Prediction Web App")
st.markdown("""
This app predicts student average scores and learning categories from any dataset.
Upload your data, select features, train models, and make predictions.
""")

# Sidebar for navigation
st.sidebar.header("Navigation")
section = st.sidebar.radio("Go to", ["Data Loading & EDA", "Model Training & Evaluation", "Predictions"])

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'reg_model' not in st.session_state:
    st.session_state.reg_model = None
if 'clf' not in st.session_state:
    st.session_state.clf = None
if 'le' not in st.session_state:
    st.session_state.le = None
if 'X_reg' not in st.session_state:
    st.session_state.X_reg = None
if 'y_reg' not in st.session_state:
    st.session_state.y_reg = None
if 'X_clf' not in st.session_state:
    st.session_state.X_clf = None
if 'y_clf' not in st.session_state:
    st.session_state.y_clf = None
if 'reg_features' not in st.session_state:
    st.session_state.reg_features = []
if 'clf_features' not in st.session_state:
    st.session_state.clf_features = []
if 'reg_target' not in st.session_state:
    st.session_state.reg_target = None
if 'clf_target' not in st.session_state:
    st.session_state.clf_target = None

# Function to load and preprocess data
def load_data(file_path=None):
    if file_path:
        data = pd.read_csv(file_path)
    else:
        data = pd.read_csv("StudentsPerformance.csv")  # Default fallback
    
    # Data Cleaning
    data.columns = data.columns.str.replace(" ", "_")
    
    # Auto-create average_score if score columns exist
    score_cols = [col for col in data.columns if 'score' in col.lower()]
    if len(score_cols) >= 3:
        data['average_score'] = data[score_cols].mean(axis=1)
        data['score_range'] = data[score_cols].max(axis=1) - data[score_cols].min(axis=1)
    
    # Auto-create learning_category if average_score exists
    if 'average_score' in data.columns:
        def categorize_learning(score):
            if score < 50:
                return 'Slow Learner'
            elif score < 75:
                return 'Mid Learner'
            else:
                return 'Fast Learner'
        data['learning_category'] = data['average_score'].apply(categorize_learning)
    
    st.session_state.data = data
    return data

# Function to train models
def train_models():
    if st.session_state.data is None:
        st.error("Data not loaded!")
        return
    
    data = st.session_state.data
    reg_features = st.session_state.reg_features
    clf_features = st.session_state.clf_features
    reg_target = st.session_state.reg_target
    clf_target = st.session_state.clf_target
    
    # Regression
    if reg_features and reg_target:
        X_reg = pd.get_dummies(data[reg_features], drop_first=True)
        y_reg = data[reg_target]
        st.session_state.X_reg = X_reg
        st.session_state.y_reg = y_reg
        
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
        reg_model = LinearRegression()
        reg_model.fit(X_train_reg, y_train_reg)
        st.session_state.reg_model = reg_model
    
    # Classification
    if clf_features and clf_target:
        X_clf = pd.get_dummies(data[clf_features], drop_first=True)
        le = LabelEncoder()
        y_clf = le.fit_transform(data[clf_target])
        st.session_state.X_clf = X_clf
        st.session_state.y_clf = y_clf
        st.session_state.le = le
        
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(random_state=42)
        clf.fit(X_train_clf, y_train_clf)
        st.session_state.clf = clf

# Section 1: Data Loading & EDA
if section == "Data Loading & EDA":
    st.header("1. Data Loading & Exploratory Data Analysis (EDA)")
    
    # File uploader
    uploaded_file = st.file_uploader("Upload your CSV dataset", type="csv")
    if uploaded_file is not None:
        data = load_data(uploaded_file)
    else:
        if st.button("Load Default Dataset"):
            data = load_data()
    
    if st.session_state.data is not None:
        data = st.session_state.data
        st.subheader("Dataset Overview")
        st.write(f"Shape: {data.shape}")
        st.dataframe(data.head())
        
        st.subheader("Missing Values Check")
        st.write(data.isnull().sum())
        
        st.subheader("Data Types")
        st.write(data.dtypes)
        
        # Correlation Heatmap (if numeric columns exist)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            st.subheader("Correlation Heatmap")
            fig, ax = plt.subplots(figsize=(5, 2))
            sns.heatmap(data[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)
        
        # Pairplot (if multiple numeric columns)
        if len(numeric_cols) > 2:
            st.subheader("Pairplot of Numeric Columns")
            fig = sns.pairplot(data[numeric_cols])
            st.pyplot(fig)
        
        # Categorical distributions
        cat_cols = data.select_dtypes(include=['object']).columns
        for col in cat_cols[:3]:  # Limit to first 3 for brevity
            st.subheader(f"Distribution of {col}")
            fig, ax = plt.subplots(figsize=(5, 2))
            data[col].value_counts().plot(kind='bar', ax=ax)
            st.pyplot(fig)

# Section 2: Model Training & Evaluation
if section == "Model Training & Evaluation":
    st.header("2. Model Training & Evaluation")
    
    if st.session_state.data is None:
        st.warning("Please load data first in the Data Loading & EDA section.")
    else:
        data = st.session_state.data
        
        # Feature Selection
        st.subheader("Select Features and Targets")
        all_cols = list(data.columns)
        
        # Regression
        st.write("**Regression (Predict Numeric Target, e.g., average_score)**")
        reg_features = st.multiselect("Select predictor features for regression", all_cols, key="reg_feat")
        reg_target_options = [col for col in all_cols if data[col].dtype in ['int64', 'float64']]
        reg_target = st.selectbox("Select target for regression", reg_target_options, key="reg_targ")
        
        # Classification
        st.write("**Classification (Predict Categorical Target, e.g., learning_category)**")
        clf_features = st.multiselect("Select predictor features for classification", all_cols, key="clf_feat")
        clf_target_options = [col for col in all_cols if data[col].dtype == 'object']
        clf_target = st.selectbox("Select target for classification", clf_target_options, key="clf_targ")
        
        # Store selections
        st.session_state.reg_features = reg_features
        st.session_state.clf_features = clf_features
        st.session_state.reg_target = reg_target
        st.session_state.clf_target = clf_target
        
        if st.button("Train Models"):
            train_models()
            st.success("Models trained successfully!")
        
        if st.session_state.reg_model is not None and st.session_state.clf is not None:
            reg_model = st.session_state.reg_model
            clf = st.session_state.clf
            le = st.session_state.le
            X_reg = st.session_state.X_reg
            y_reg = st.session_state.y_reg
            X_clf = st.session_state.X_clf
            y_clf = st.session_state.y_clf
            
            # Regression Evaluation
            st.subheader("Regression Model Evaluation")
            X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
            y_pred_reg = reg_model.predict(X_test_reg)
            st.write("Mean Squared Error:", mean_squared_error(y_test_reg, y_pred_reg))
            st.write("R² Score:", r2_score(y_test_reg, y_pred_reg))
            
            fig, ax = plt.subplots()
            ax.scatter(y_test_reg, y_pred_reg, alpha=0.7, color="blue")
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.set_title("Actual vs Predicted")
            st.pyplot(fig)
            
            # Classification Evaluation
            st.subheader("Classification Model Evaluation")
            X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)
            y_pred_clf = clf.predict(X_test_clf)
            st.write("Accuracy:", accuracy_score(y_test_clf, y_pred_clf))
            st.text("Classification Report:")
            st.text(classification_report(y_test_clf, y_pred_clf, target_names=le.classes_))
            
            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_estimator(clf, X_test_clf, y_test_clf, display_labels=le.classes_, cmap="Blues", ax=ax)
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)
            
            # Feature Importance
            st.subheader("Feature Importance (Classification)")
            importances = pd.Series(clf.feature_importances_, index=X_clf.columns)
            fig, ax = plt.subplots(figsize=(7,3))
            importances.sort_values(ascending=False).plot(kind='bar', ax=ax, color='orange')
            ax.set_title("Feature Importance")
            st.pyplot(fig)

# Section 3: Predictions
if section == "Predictions":
    st.header("3. Make Predictions")
    
    if st.session_state.reg_model is None or st.session_state.clf is None:
        st.warning("Please train models first in the Model Training & Evaluation section.")
    else:
        reg_model = st.session_state.reg_model
        clf = st.session_state.clf
        le = st.session_state.le
        X_reg = st.session_state.X_reg
        X_clf = st.session_state.X_clf
        reg_features = st.session_state.reg_features
        clf_features = st.session_state.clf_features
        
        st.subheader("Input Features for Prediction")
        
        # Dynamic input form based on selected features
        input_data = {}
        for feat in set(reg_features + clf_features):  # Unique features
            if st.session_state.data[feat].dtype == 'object':
                unique_vals = st.session_state.data[feat].unique()
                input_data[feat] = st.selectbox(f"Select {feat}", unique_vals)
            else:
                input_data[feat] = st.number_input(f"Enter {feat}", value=float(st.session_state.data[feat].mean()))
        
        if st.button("Predict"):
            input_df = pd.DataFrame([input_data])
            input_encoded_reg = pd.get_dummies(input_df, drop_first=True)
            input_encoded_clf = input_encoded_reg.copy()
            
            # Align columns
            for col in X_reg.columns:
                if col not in input_encoded_reg.columns:
                    input_encoded_reg[col] = 0
            input_encoded_reg = input_encoded_reg[X_reg.columns]
            
            for col in X_clf.columns:
                if col not in input_encoded_clf.columns:
                    input_encoded_clf[col] = 0
            input_encoded_clf = input_encoded_clf[X_clf.columns]
            
            # Predictions
            pred_reg = reg_model.predict(input_encoded_reg)[0] if reg_model else "N/A"
            pred_clf_encoded = clf.predict(input_encoded_clf)[0] if clf else "N/A"
            pred_clf = le.inverse_transform([pred_clf_encoded])[0] if clf else "N/A"
            
            st.subheader("Predictions")
            st.write(f"Predicted {st.session_state.reg_target}: {pred_reg}")
            st.write(f"Predicted {st.session_state.clf_target}: {pred_clf}")

# Footer
st.markdown("---")
st.markdown("**Note:** Ensure your data has numeric targets for regression and categorical for classification.")
