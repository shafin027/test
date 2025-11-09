import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from collections import Counter

# --- 1. Data Cleaning and Feature Engineering Functions ---

@st.cache_data
def load_and_preprocess_data(file_path='admission.csv'):
    """Loads, cleans, engineers features, and prepares data for training."""
    
    # Cleaning functions (defined internally for self-containment)
    def clean_and_simplify_funding(df):
        funding_map = {
            'Self Financed': 'Self Financed',
            'Supervisor\'s funding (RA)/TA': 'Supervisor/RA/TA',
            'Supervisor\'s funding (RA)': 'Supervisor/RA/TA',
            'University Scholarship': 'University Scholarship',
            'Governtment Scholarship': 'Scholarship/Other',
            'Other': 'Scholarship/Other'
        }
        df['Funding_Simplified'] = df['Funding type'].astype(str).apply(
            lambda x: funding_map.get(x.split('(')[0].strip(), 'Scholarship/Other')
        )
        return df[df['Funding_Simplified'] != 'nan']

    def extract_cgpa(cgpa_str):
        if pd.isna(cgpa_str): return np.nan
        s = str(cgpa_str).lower().strip().replace(' ', '').replace('gpa', '')
        match = re.search(r'(\d\.\d+)', s)
        if match: return float(match.group(1))
        if '/' in s:
            try:
                num, den = map(float, s.split('/'))
                if den == 4.0: return num
            except ValueError: pass
        s = re.sub(r'[^\d\.]', '', s)
        try:
            if s: return float(s)
        except ValueError: return np.nan
        return np.nan

    def extract_ielts_score(score_str):
        if pd.isna(score_str): return np.nan
        s = str(score_str).lower().strip()
        match = re.search(r'^\s*(\d+(\.\d+)?)\s*$', s)
        if match: return float(match.group(1))
        scores = re.findall(r'(\d+\.\d+|\d+)', s)
        if len(scores) >= 4:
            try:
                float_scores = [float(sc) for sc in scores[:4]]
                return np.mean(float_scores)
            except ValueError: return np.nan
        return np.nan

    def extract_numerical_count(count_str):
        if pd.isna(count_str) or str(count_str).lower().strip() in ['n', 'nan', 'n/a', '0', '.', 'no']: return 0.0
        s = str(count_str).lower()
        match = re.search(r'(\d+)', s)
        if match: return float(match.group(1))
        if 'international' in s or 'national' in s: return 1.0
        return 0.0

    def extract_research_experience(exp_str):
        if pd.isna(exp_str) or str(exp_str).lower().strip() in ['n', 'nan', 'n/a', '0', '.', 'no']: return 0.0
        total_years = 0.0
        s = str(exp_str).lower()
        year_match = re.search(r'(\d+(\.\d+)?)\s*year[s]?', s)
        if year_match: total_years += float(year_match.group(1))
        month_match = re.search(r'(\d+)\s*month[s]?', s)
        if month_match: total_years += float(month_match.group(1)) / 12
        if total_years == 0.0 and ('research' in s or 'project' in s or 'thesis' in s): return 0.5
        return total_years

    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: The file '{file_path}' was not found. Please ensure it is in the same directory as the script.")
        return None, None, None, None, None

    # Apply feature engineering
    df = clean_and_simplify_funding(df)
    df['CGPA_Clean'] = df['CGPA'].apply(extract_cgpa)
    df['IELTS_Score_Clean'] = df['IELTS/TOEFL Score'].apply(extract_ielts_score)
    df['Pubs_Count'] = df['No of Publications'].apply(extract_numerical_count)
    df['Research_Years'] = df['Reseach Experiences'].apply(extract_research_experience)

    # Select features and target
    X = df[['CGPA_Clean', 'IELTS_Score_Clean', 'Pubs_Count', 'Research_Years', 'Degree type']].copy()
    y = df['Funding_Simplified'].copy()

    # Imputation for numerical features
    for col in ['CGPA_Clean', 'IELTS_Score_Clean']:
        X[col].fillna(X[col].median(), inplace=True)

    # Convert categorical features to numerical (One-Hot Encoding)
    X = pd.get_dummies(X, columns=['Degree type'], drop_first=True)
    
    # Encode target variable
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Store feature names for consistency in prediction
    feature_names = X.columns.tolist()

    return X, y_encoded, le, feature_names, df['Funding_Simplified'].unique().tolist()


# --- 2. Model Training ---

@st.cache_resource
def train_models(X, y_encoded, feature_names):
    """Trains Random Forest, AdaBoost, XGBoost, and Neural Network models."""
    
    st.info("Training four models (Random Forest, AdaBoost, XGBoost, Neural Network)... This may take a moment.")
    
    # 1. Scale/Standardize data for models sensitive to scale (NN)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
    )
    X_train_scaled, X_test_scaled, _, _ = train_test_split(
        X_scaled, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
    )

    # Convert y for Neural Network (One-Hot Encoding for multi-class)
    y_train_nn = to_categorical(y_train)
    y_test_nn = to_categorical(y_test)
    num_classes = y_train_nn.shape[1]
    input_dim = X_train_scaled.shape[1]

    models = {}
    reports = {}
    
    # --- A. Random Forest Classifier ---
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=5, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model
    reports['Random Forest'] = classification_report(y_test, rf_model.predict(X_test), output_dict=True, zero_division=0)

    # --- B. AdaBoost Classifier ---
    ada_model = AdaBoostClassifier(n_estimators=100, random_state=42, algorithm='SAMME') # SAMME required for multi-class
    ada_model.fit(X_train, y_train)
    models['AdaBoost'] = ada_model
    reports['AdaBoost'] = classification_report(y_test, ada_model.predict(X_test), output_dict=True, zero_division=0)

    # --- C. XGBoost Classifier ---
    xgb_model = XGBClassifier(objective='multi:softmax', n_estimators=100, learning_rate=0.1, use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model
    reports['XGBoost'] = classification_report(y_test, xgb_model.predict(X_test), output_dict=True, zero_division=0)

    # --- D. Simple Neural Network ---
    nn_model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    nn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train NN model (a few epochs for speed)
    nn_model.fit(X_train_scaled, y_train_nn, epochs=15, batch_size=32, verbose=0)
    models['Neural Network'] = nn_model
    
    # Evaluate NN
    y_pred_nn_prob = nn_model.predict(X_test_scaled, verbose=0)
    y_pred_nn = np.argmax(y_pred_nn_prob, axis=1)
    reports['Neural Network'] = classification_report(y_test, y_pred_nn, output_dict=True, zero_division=0)

    # Store necessary components for prediction
    training_data_components = {
        'scaler': scaler,
        'feature_names': feature_names
    }
    
    return models, reports, training_data_components


# --- 3. Prediction Function ---

def make_prediction_ensemble(models, input_data, le, training_components):
    """Makes a prediction using all models and returns confidence scores for each class."""
    
    # Prepare input data into the correct feature vector format
    input_df = pd.DataFrame([input_data])
    
    # One-Hot Encoding for 'Degree type'
    input_df = pd.get_dummies(input_df, columns=['Degree type'], drop_first=True)
    
    # Ensure all original training features are present (set missing to 0)
    for feature in training_components['feature_names']:
        if feature not in input_df.columns:
            input_df[feature] = 0.0

    # Reorder columns to match training order
    X_pred = input_df[training_components['feature_names']]

    all_predictions = []
    
    for name, model in models.items():
        if name == 'Neural Network':
            # Apply scaling and predict for NN
            X_pred_scaled = training_components['scaler'].transform(X_pred)
            probabilities = model.predict(X_pred_scaled, verbose=0)[0]
            predicted_class_idx = np.argmax(probabilities)
        else:
            # Standard predict for tree-based models
            probabilities = model.predict_proba(X_pred)[0]
            predicted_class_idx = np.argmax(probabilities)
        
        all_predictions.append(predicted_class_idx)

    # --- Ensemble Prediction and Percentage Calculation ---
    
    # 1. Ensemble (Voting): The most frequent prediction among the models is the final prediction
    ensemble_count = Counter(all_predictions)
    final_prediction_idx = ensemble_count.most_common(1)[0][0]
    final_prediction_label = le.inverse_transform([final_prediction_idx])[0]
    
    # 2. Confidence/Percentage: Calculate the percentage of models that voted for the final prediction
    total_models = len(models)
    models_voted_for_final = ensemble_count[final_prediction_idx]
    confidence_percentage = (models_voted_for_final / total_models)
    
    # 3. Individual model results for the table
    individual_results = []
    for i, model_name in enumerate(models.keys()):
        pred_idx = all_predictions[i]
        pred_label = le.inverse_transform([pred_idx])[0]
        # Calculate confidence based on the prediction probability from the single model (where possible)
        if model_name != 'Neural Network':
             confidence_proba = models[model_name].predict_proba(X_pred)[0, pred_idx]
        else:
             # For NN, we re-run prediction to get probability accurately, this is simplified for Streamlit
             X_pred_scaled = training_components['scaler'].transform(X_pred)
             confidence_proba = models[model_name].predict(X_pred_scaled, verbose=0)[0, pred_idx]
        
        individual_results.append({
            'Model': model_name,
            'Prediction': pred_label,
            'Confidence': confidence_proba
        })

    return final_prediction_label, confidence_percentage, individual_results


# --- 4. Streamlit App Layout ---

def main():
    st.set_page_config(page_title="Admission Funding Predictor", layout="wide")
    st.title("🎓 Multi-Model Admission Funding Prediction")
    st.markdown("This dashboard trains and compares **Random Forest, AdaBoost, XGBoost, and a Neural Network** to predict the most likely **Funding Type** for an applicant.")
    
    # --- Load Data and Train Models ---
    X, y_encoded, le, feature_names, target_names = load_and_preprocess_data()
    
    if X is None:
        return # Stop if file loading failed

    # Ensure to load Keras dependencies lazily
    try:
        models, reports, training_components = train_models(X, y_encoded, feature_names)
    except Exception as e:
        st.error(f"An error occurred during model training. Ensure all dependencies (like TensorFlow, XGBoost) are correctly installed. Error: {e}")
        return


    # Get the unique degree types for the input form
    # Using a standard list of common degree types for user-friendly input
    common_degree_types = ['Masters', 'M.Engg.', 'PhD', 'Undergraduate', 'PostDoc'] 

    st.sidebar.header("Applicant Credentials")
    
    # --- User Input Form ---
    with st.sidebar.form("input_form"):
        st.subheader("Enter Applicant Data")
        
        # Collect five key features
        cgpa = st.number_input("CGPA (e.g., 3.0 to 4.0)", min_value=1.0, max_value=4.0, value=3.65, step=0.01)
        ielts = st.number_input("IELTS/TOEFL Avg. Score (e.g., 6.5 to 9.0)", min_value=1.0, max_value=9.0, value=7.5, step=0.1)
        pubs = st.number_input("No. of Publications (Approximate)", min_value=0, value=2, step=1)
        research_years = st.number_input("Research Experience (Years)", min_value=0.0, value=1.5, step=0.1)
        degree_type = st.selectbox("Target Degree Type", options=sorted(list(set(common_degree_types))))
        
        submitted = st.form_submit_button("Predict Funding Type")

    # --- Prediction & Results Section ---
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("Prediction Results")
        if submitted:
            # Prepare input data dictionary
            input_data = {
                'CGPA_Clean': cgpa,
                'IELTS_Score_Clean': ielts,
                'Pubs_Count': pubs,
                'Research_Years': research_years,
                'Degree type': degree_type
            }

            final_label, ensemble_confidence, individual_results = make_prediction_ensemble(
                models, input_data, le, training_components
            )

            # Display Ensemble Result
            st.success(f"**Final Predicted Funding Type: {final_label}**")
            st.markdown(f"**Ensemble Confidence (Model Agreement):** **{ensemble_confidence * 100:.0f}%** of models voted for this outcome.")
            
            st.subheader("Individual Model Predictions")
            results_df = pd.DataFrame(individual_results)
            results_df['Confidence'] = results_df['Confidence'].apply(lambda x: f"{x * 100:.2f}%")
            results_df.index = results_df.index + 1
            st.dataframe(results_df.sort_values(by='Confidence', ascending=False), use_container_width=True)

    with col2:
        st.header("Model Comparison & Performance")
        
        # Compare F1-Scores across models
        f1_scores = {}
        for model_name, report in reports.items():
            # Use weighted avg F1-score for overall performance
            f1_scores[model_name] = report.get('weighted avg', {}).get('f1-score', 0)
        
        model_metrics_df = pd.DataFrame({
            'Model': f1_scores.keys(),
            'Weighted F1-Score': [f"{score:.4f}" for score in f1_scores.values()],
            'Accuracy': [f"{report.get('accuracy', 0):.4f}" for report in reports.values()]
        }).sort_values(by='Weighted F1-Score', ascending=False)
        model_metrics_df.index = model_metrics_df.index + 1
        
        st.subheader("Overall Model Performance (Weighted F1-Score is Key)")
        st.dataframe(model_metrics_df, use_container_width=True)
        
        # Display Feature Importance for the best tree-based model (usually XGBoost/RF)
        best_tree_model_name = 'XGBoost' if f1_scores.get('XGBoost', 0) >= f1_scores.get('Random Forest', 0) else 'Random Forest'
        
        st.subheader(f"{best_tree_model_name} Feature Importance")
        
        if best_tree_model_name in models:
            feature_importances = pd.Series(
                models[best_tree_model_name].feature_importances_, 
                index=training_components['feature_names']
            ).sort_values(ascending=False).head(5)
            st.bar_chart(feature_importances)


if __name__ == "__main__":
    # Import TensorFlow here to ensure it is available when main() runs
    try:
        import tensorflow as tf
    except ImportError:
        st.error("TensorFlow is required for the Neural Network model. Please ensure it is installed.")
        # Exit or provide a path to continue without NN if necessary, 
        # but for this request, we assume all libraries are present.
        pass 
    main()