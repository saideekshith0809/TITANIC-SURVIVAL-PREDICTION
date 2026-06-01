import json
import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Mapping dictionaries for encoding
SEX_MAP = {'male': 1, 'female': 0}
EMBARKED_MAP = {'C': 0, 'Q': 1, 'S': 2}
TITLE_MAP = {'Mr': 0, 'Miss': 1, 'Mrs': 2, 'Master': 3, 'Special': 4}
DECK_MAP = {'U': 0, 'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'T': 8}
FAMILY_TYPE_MAP = {'Alone': 0, 'Small': 1, 'Large': 2}

def load_dataset():
    """Load dataset from active JSON database dump, local raw CSV, or download from GitHub."""
    json_path = 'passengers_train.json'
    raw_csv_path = 'titanic_raw.csv'
    
    if os.path.exists(json_path):
        print(f"Loading active dataset from MongoDB dump: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
            # Standardize columns to match Kaggle naming if they were saved in camelCase/lowercase
            column_mapping = {
                'passengerId': 'passengerid',
                'pclass': 'pclass',
                'name': 'name',
                'sex': 'sex',
                'age': 'age',
                'sibsp': 'sibsp',
                'parch': 'parch',
                'ticket': 'ticket',
                'fare': 'fare',
                'cabin': 'cabin',
                'embarked': 'embarked',
                'survived': 'survived'
            }
            df = df.rename(columns={c: column_mapping[c] for c in df.columns if c in column_mapping})
            return df
        except Exception as e:
            print(f"Error loading {json_path}: {e}. Falling back...")
            
    if not os.path.exists(raw_csv_path):
        url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
        print(f"Downloading raw Titanic dataset from: {url}")
        try:
            urllib.request.urlretrieve(url, raw_csv_path)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download dataset: {e}")
            import seaborn as sns
            print("Loading Seaborn default dataset as final fallback...")
            df = sns.load_dataset('titanic')
            df['passengerid'] = df.index + 1
            df['name'] = "Passenger " + df['passengerid'].astype(str)
            df['ticket'] = ""
            df['cabin'] = ""
            return df

    print(f"Loading dataset from raw CSV: {raw_csv_path}")
    df = pd.read_csv(raw_csv_path)
    df.columns = [c.lower() for c in df.columns]
    return df

def clean_and_validate(df):
    """Perform data cleaning, validation, and duplicate removal."""
    print(f"Initial shape: {df.shape}")
    
    # Remove exact duplicate passenger records
    initial_rows = len(df)
    df = df.drop_duplicates(subset=['name', 'age', 'ticket', 'fare'])
    removed_dups = initial_rows - len(df)
    if removed_dups > 0:
        print(f"Removed {removed_dups} duplicate records.")

    # Fill basic blank strings
    df['name'] = df['name'].fillna('').astype(str).str.strip()
    df['ticket'] = df['ticket'].fillna('').astype(str).str.strip()
    df['cabin'] = df['cabin'].fillna('Unknown').astype(str).str.strip()
    df['sex'] = df['sex'].fillna('male').astype(str).str.lower().str.strip()
    df['embarked'] = df['embarked'].fillna('S').astype(str).str.upper().str.strip()
    
    # Handle passenger ID
    if 'passengerid' not in df.columns:
        df['passengerid'] = range(1, len(df) + 1)
        
    return df

def extract_title(name):
    """Helper to extract passenger title from name."""
    if not name:
        return 'Mr'
    parts = name.split(',')
    if len(parts) < 2:
        return 'Mr'
    salutation = parts[1].split('.')[0].strip()
    
    # Map rare titles
    if salutation in ['Mlle', 'Ms']:
        return 'Miss'
    elif salutation == 'Mme':
        return 'Mrs'
    elif salutation in ['Lady', 'the Countess', 'Countess', 'Dona', 'Dr (Female)']:
        return 'Mrs'
    elif salutation in ['Sir', 'Don', 'Jonkheer', 'Major', 'Col', 'Capt', 'Rev', 'Dr', 'Master']:
        if salutation == 'Master':
            return 'Master'
        elif salutation in ['Dr', 'Rev', 'Col', 'Major', 'Capt']:
            return 'Special'
        else:
            return 'Mr'
    else:
        # Standard fallback based on sex if unknown title
        return 'Mr'

def run_outlier_detection(df):
    """Detect outliers in age and fare using the IQR method."""
    stats = {}
    for col in ['age', 'fare']:
        values = df[col].dropna()
        if len(values) == 0:
            stats[col] = {'q1': 0, 'q3': 0, 'iqr': 0, 'lower': 0, 'upper': 0, 'outlier_count': 0}
            continue
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        stats[col] = {
            'q1': float(q1),
            'q3': float(q3),
            'iqr': float(iqr),
            'lower': float(lower),
            'upper': float(upper),
            'outlier_count': int(len(outliers))
        }
    print(f"Outliers detected: Age outliers={stats['age']['outlier_count']}, Fare outliers={stats['fare']['outlier_count']}")
    return stats

def feature_engineering(df):
    """Engineers all features for Titanic survival analysis."""
    # 1. Title Extraction
    df['title'] = df['name'].apply(extract_title)
    
    # 2. Imputation of Age by Title group median
    title_medians = df.groupby('title')['age'].median().to_dict()
    global_median_age = df['age'].median()
    if pd.isna(global_median_age):
        global_median_age = 28.0
        
    def impute_age(row):
        if pd.isna(row['age']) or row['age'] <= 0:
            return title_medians.get(row['title'], global_median_age)
        return row['age']
    
    df['age'] = df.apply(impute_age, axis=1)
    
    # 3. Imputation of Fare by Class median
    class_medians = df.groupby('pclass')['fare'].median().to_dict()
    global_median_fare = df['fare'].median()
    if pd.isna(global_median_fare):
        global_median_fare = 14.45
        
    def impute_fare(row):
        if pd.isna(row['fare']) or row['fare'] < 0:
            return class_medians.get(row['pclass'], global_median_fare)
        return row['fare']
    
    df['fare'] = df.apply(impute_fare, axis=1)
    
    # 4. Embarked Mode Imputation
    emb_mode = df['embarked'].mode()
    emb_mode_val = emb_mode[0] if len(emb_mode) > 0 else 'S'
    df['embarked'] = df['embarked'].fillna(emb_mode_val)
    df['embarked'] = df['embarked'].replace({'': emb_mode_val, ' ': emb_mode_val})
    
    # 5. Family Size Calculation
    df['family_size'] = df['sibsp'] + df['parch'] + 1
    
    # 6. Is Alone Detection
    df['is_alone'] = (df['family_size'] == 1).astype(int)
    
    # 7. Has Cabin Feature
    df['has_cabin'] = (df['cabin'] != 'Unknown').astype(int)
    
    # 8. Deck Extraction
    def get_deck(cab):
        if not cab or cab == 'Unknown':
            return 'U'
        first_letter = cab.strip().upper()[0]
        if first_letter in DECK_MAP:
            return first_letter
        return 'U'
    df['deck'] = df['cabin'].apply(get_deck)
    
    # 9. Fare Per Person
    df['fare_per_person'] = df['fare'] / df['family_size']
    
    # 10. Age Group
    def get_age_group(age):
        if age < 12:
            return 'Child'
        elif age < 18:
            return 'Teen'
        elif age < 60:
            return 'Adult'
        else:
            return 'Senior'
    df['age_group'] = df['age'].apply(get_age_group)
    
    # 11. Ticket Group Size
    ticket_counts = df['ticket'].value_counts().to_dict()
    def get_ticket_size(t):
        if not t or t == '':
            return 1
        return ticket_counts.get(t, 1)
    df['ticket_group_size'] = df['ticket'].apply(get_ticket_size)
    
    # 12. Family Type
    def get_family_type(size):
        if size == 1:
            return 'Alone'
        elif size <= 4:
            return 'Small'
        else:
            return 'Large'
    df['family_type'] = df['family_size'].apply(get_family_type)
    
    # Save imputation maps for JSON
    impute_maps = {
        'age_by_title': {k: float(v) if not pd.isna(v) else 28.0 for k, v in title_medians.items()},
        'fare_by_class': {str(k): float(v) if not pd.isna(v) else 14.45 for k, v in class_medians.items()},
        'embarked_mode': emb_mode_val,
        'global_median_age': float(global_median_age),
        'global_median_fare': float(global_median_fare)
    }
    
    return df, impute_maps

def encode_features(df):
    """Encode all categorical features numerically using defined dictionaries."""
    df_encoded = df.copy()
    
    # Map variables
    df_encoded['sex'] = df_encoded['sex'].map(SEX_MAP).fillna(1).astype(int) # Fallback to male
    df_encoded['embarked'] = df_encoded['embarked'].map(EMBARKED_MAP).fillna(2).astype(int) # Fallback to S
    df_encoded['title'] = df_encoded['title'].map(TITLE_MAP).fillna(0).astype(int) # Mr
    df_encoded['deck'] = df_encoded['deck'].map(DECK_MAP).fillna(0).astype(int) # U
    df_encoded['family_type'] = df_encoded['family_type'].map(FAMILY_TYPE_MAP).fillna(0).astype(int) # Alone
    df_encoded['age_group'] = df_encoded['age_group'].map({'Child': 0, 'Teen': 1, 'Adult': 2, 'Senior': 3}).fillna(2).astype(int)
    
    return df_encoded

def serialize_tree_node(tree, node_id=0):
    """Recursively serialize scikit-learn Decision Tree structure."""
    left_child = tree.children_left[node_id]
    right_child = tree.children_right[node_id]
    
    if left_child == -1 and right_child == -1:
        # Leaf Node: return distribution probability of Survived (class 1)
        val = tree.value[node_id][0]
        prob = float(val[1] / sum(val)) if sum(val) > 0 else 0.0
        return {"leaf": True, "prob": prob}
    else:
        # Split Node: features and thresholds
        return {
            "leaf": False,
            "feature_idx": int(tree.feature[node_id]),
            "threshold": float(tree.threshold[node_id]),
            "left": serialize_tree_node(tree, left_child),
            "right": serialize_tree_node(tree, right_child)
        }

def get_curve_points(y_true, y_prob):
    """Get exact, downsampled curve coordinates (FPR/TPR and Recall/Precision) for frontend Chart.js drawing."""
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_points = [{"x": float(f), "y": float(t)} for f, t in zip(fpr, tpr)]
    # Downsample if too many points (> 30)
    if len(roc_points) > 30:
        indices = np.linspace(0, len(roc_points) - 1, 30, dtype=int)
        roc_points = [roc_points[i] for i in indices]
        if roc_points[-1]["x"] != 1.0 or roc_points[-1]["y"] != 1.0:
            roc_points.append({"x": 1.0, "y": 1.0})
            
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_points = [{"x": float(r), "y": float(p)} for r, p in zip(recall, precision)]
    # Downsample
    if len(pr_points) > 30:
        indices = np.linspace(0, len(pr_points) - 1, 30, dtype=int)
        pr_points = [pr_points[i] for i in indices]
        
    return roc_points, pr_points

def main():
    # Load configuration if exists
    config = {}
    if os.path.exists('train_config.json'):
        try:
            with open('train_config.json', 'r') as f:
                config = json.load(f)
            print("Loaded training configuration:", config)
        except Exception as e:
            print("Could not load train_config.json, using defaults:", e)
            
    test_split = config.get('test_split', 0.2)
    cv_folds = config.get('cv_folds', 5)
    random_state = config.get('random_state', 42)
    
    # 1. LOAD AND PREPROCESS DATA
    df = load_dataset()
    df = clean_and_validate(df)
    
    # Outliers stats
    outliers_stats = run_outlier_detection(df)
    
    # Feature Engineering
    df_feat, impute_maps = feature_engineering(df)
    
    # Encoding
    df_encoded = encode_features(df_feat)
    
    # Feature list in order
    feature_cols = [
        'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked',
        'family_size', 'is_alone', 'title', 'has_cabin', 'deck',
        'fare_per_person', 'age_group', 'ticket_group_size', 'family_type'
    ]
    target_col = 'survived'
    
    X = df_encoded[feature_cols]
    y = df_encoded[target_col]
    
    print("\nTraining feature dimensions:", X.shape)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, random_state=random_state, stratify=y
    )
    
    # Fit Scaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)
    
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'feature_names': feature_cols
    }
    
    # 2. MODEL TUNING AND TRAINING
    models_metrics = {}
    serialized_models = {}
    charts_curves = {}
    
    # --- MODEL 1: LOGISTIC REGRESSION ---
    print("\nTraining Logistic Regression...")
    lr_grid = {'C': [0.01, 0.1, 1.0, 10.0]}
    lr_gs = GridSearchCV(LogisticRegression(max_iter=1000, random_state=random_state), lr_grid, cv=cv_folds)
    lr_gs.fit(X_train_scaled, y_train)
    best_lr = lr_gs.best_estimator_
    print("Best LR parameters:", lr_gs.best_params_)
    
    lr_cv = cross_val_score(best_lr, X_all_scaled, y, cv=cv_folds).mean()
    lr_preds = best_lr.predict(X_test_scaled)
    lr_probs = best_lr.predict_proba(X_test_scaled)[:, 1]
    
    lr_cm = confusion_matrix(y_test, lr_preds).tolist()
    lr_roc_pts, lr_pr_pts = get_curve_points(y_test, lr_probs)
    
    models_metrics['lr'] = {
        'cv_mean': float(lr_cv),
        'test_acc': float(accuracy_score(y_test, lr_preds)),
        'precision': float(precision_score(y_test, lr_preds)),
        'recall': float(recall_score(y_test, lr_preds)),
        'f1': float(f1_score(y_test, lr_preds)),
        'auc': float(roc_auc_score(y_test, lr_probs)),
        'cm': lr_cm,
        'importances': best_lr.coef_[0].tolist() # Weights as importance
    }
    
    serialized_models['lr'] = {
        'coef': best_lr.coef_[0].tolist(),
        'intercept': float(best_lr.intercept_[0])
    }
    charts_curves['lr'] = {'roc': lr_roc_pts, 'pr': lr_pr_pts}
    
    # --- MODEL 2: DECISION TREE ---
    print("\nTraining Decision Tree...")
    dt_grid = {'max_depth': [3, 4, 5, 6, 7], 'min_samples_split': [2, 5, 10]}
    dt_gs = GridSearchCV(DecisionTreeClassifier(random_state=random_state), dt_grid, cv=cv_folds)
    dt_gs.fit(X_train_scaled, y_train)
    best_dt = dt_gs.best_estimator_
    print("Best DT parameters:", dt_gs.best_params_)
    
    dt_cv = cross_val_score(best_dt, X_all_scaled, y, cv=cv_folds).mean()
    dt_preds = best_dt.predict(X_test_scaled)
    dt_probs = best_dt.predict_proba(X_test_scaled)[:, 1]
    
    dt_cm = confusion_matrix(y_test, dt_preds).tolist()
    dt_roc_pts, dt_pr_pts = get_curve_points(y_test, dt_probs)
    
    models_metrics['dt'] = {
        'cv_mean': float(dt_cv),
        'test_acc': float(accuracy_score(y_test, dt_preds)),
        'precision': float(precision_score(y_test, dt_preds)),
        'recall': float(recall_score(y_test, dt_preds)),
        'f1': float(f1_score(y_test, dt_preds)),
        'auc': float(roc_auc_score(y_test, dt_probs)),
        'cm': dt_cm,
        'importances': best_dt.feature_importances_.tolist()
    }
    
    serialized_models['dt'] = serialize_tree_node(best_dt.tree_)
    charts_curves['dt'] = {'roc': dt_roc_pts, 'pr': dt_pr_pts}
    
    # --- MODEL 3: RANDOM FOREST ---
    print("\nTraining Random Forest...")
    rf_grid = {'n_estimators': [10, 20, 30], 'max_depth': [3, 4, 5, 6]}
    rf_gs = GridSearchCV(RandomForestClassifier(random_state=random_state), rf_grid, cv=cv_folds)
    rf_gs.fit(X_train_scaled, y_train)
    best_rf = rf_gs.best_estimator_
    print("Best RF parameters:", rf_gs.best_params_)
    
    rf_cv = cross_val_score(best_rf, X_all_scaled, y, cv=cv_folds).mean()
    rf_preds = best_rf.predict(X_test_scaled)
    rf_probs = best_rf.predict_proba(X_test_scaled)[:, 1]
    
    rf_cm = confusion_matrix(y_test, rf_preds).tolist()
    rf_roc_pts, rf_pr_pts = get_curve_points(y_test, rf_probs)
    
    models_metrics['rf'] = {
        'cv_mean': float(rf_cv),
        'test_acc': float(accuracy_score(y_test, rf_preds)),
        'precision': float(precision_score(y_test, rf_preds)),
        'recall': float(recall_score(y_test, rf_preds)),
        'f1': float(f1_score(y_test, rf_preds)),
        'auc': float(roc_auc_score(y_test, rf_probs)),
        'cm': rf_cm,
        'importances': best_rf.feature_importances_.tolist()
    }
    
    serialized_models['rf'] = [serialize_tree_node(est.tree_) for est in best_rf.estimators_]
    charts_curves['rf'] = {'roc': rf_roc_pts, 'pr': rf_pr_pts}
    
    # --- MODEL 4: SVM ---
    print("\nTraining Support Vector Machine (Platt Calibrated)...")
    svm_grid = {'C': [0.1, 1.0, 10.0], 'gamma': ['scale', 'auto', 0.01, 0.1]}
    svm_gs = GridSearchCV(SVC(probability=True, random_state=random_state), svm_grid, cv=cv_folds)
    svm_gs.fit(X_train_scaled, y_train)
    best_svm = svm_gs.best_estimator_
    print("Best SVM parameters:", svm_gs.best_params_)
    
    svm_cv = cross_val_score(best_svm, X_all_scaled, y, cv=cv_folds).mean()
    svm_preds = best_svm.predict(X_test_scaled)
    svm_probs = best_svm.predict_proba(X_test_scaled)[:, 1]
    
    svm_cm = confusion_matrix(y_test, svm_preds).tolist()
    svm_roc_pts, svm_pr_pts = get_curve_points(y_test, svm_probs)
    
    # Feature importance proxy for SVM: absolute coefficients if linear, otherwise permutation/distance importance
    # We can use permutation importances, or just pre-calculated defaults, or RBF distance weight.
    # To keep it simple, we can approximate it by measuring standard feature variances or permutation importances.
    # Let's write a simple permutation importance to get realistic weights
    from sklearn.inspection import permutation_importance
    svm_imp_result = permutation_importance(best_svm, X_test_scaled, y_test, n_repeats=5, random_state=random_state)
    svm_importances = svm_imp_result.importances_mean.tolist()
    
    models_metrics['svm'] = {
        'cv_mean': float(svm_cv),
        'test_acc': float(accuracy_score(y_test, svm_preds)),
        'precision': float(precision_score(y_test, svm_preds)),
        'recall': float(recall_score(y_test, svm_preds)),
        'f1': float(f1_score(y_test, svm_preds)),
        'auc': float(roc_auc_score(y_test, svm_probs)),
        'cm': svm_cm,
        'importances': svm_importances
    }
    
    # RBF SVM parameters for client-side evaluation
    # f(x) = Sum (dual_coef[i] * exp(-gamma * ||x - sv[i]||^2)) + intercept
    # Platt scaling: prob = 1 / (1 + exp(probA * f(x) + probB))
    serialized_models['svm'] = {
        'support_vectors': best_svm.support_vectors_.tolist(),
        'dual_coef': best_svm.dual_coef_[0].tolist(),
        'intercept': float(best_svm.intercept_[0]),
        'gamma': float(best_svm._gamma),
        'probA': float(best_svm.probA_[0]),
        'probB': float(best_svm.probB_[0])
    }
    charts_curves['svm'] = {'roc': svm_roc_pts, 'pr': svm_pr_pts}
    
    # 3. EXTRA ENSEMBLE METRICS (Averaged Probability)
    print("\nTraining Ensemble (Average probability)...")
    ens_probs = (lr_probs + dt_probs + rf_probs + svm_probs) / 4
    ens_preds = (ens_probs >= 0.5).astype(int)
    ens_cm = confusion_matrix(y_test, ens_preds).tolist()
    ens_roc_pts, ens_pr_pts = get_curve_points(y_test, ens_probs)
    
    # Feature importances for ensemble = average of RF and DT
    ens_importances = ((np.array(models_metrics['rf']['importances']) + np.array(models_metrics['dt']['importances'])) / 2).tolist()
    
    models_metrics['ensemble'] = {
        'cv_mean': float((lr_cv + dt_cv + rf_cv + svm_cv) / 4),
        'test_acc': float(accuracy_score(y_test, ens_preds)),
        'precision': float(precision_score(y_test, ens_preds)),
        'recall': float(recall_score(y_test, ens_preds)),
        'f1': float(f1_score(y_test, ens_preds)),
        'auc': float(roc_auc_score(y_test, ens_probs)),
        'cm': ens_cm,
        'importances': ens_importances
    }
    charts_curves['ensemble'] = {'roc': ens_roc_pts, 'pr': ens_pr_pts}
    
    # Determine best model
    best_model_name = max(models_metrics, key=lambda k: models_metrics[k]['auc'])
    print(f"\nBest Model selected: {best_model_name.upper()} (AUC = {models_metrics[best_model_name]['auc']:.4f})")
    
    # 4. COMPUTE CORRELATION HEATMAP DATA
    corr_matrix = X.corr().fillna(0).values.tolist()
    
    # 5. COMPUTE GROUPED STATS FOR VISUALIZATIONS
    # Survival by class & gender
    class_sex_mean = df.groupby(['pclass', 'sex'])[target_col].mean().unstack()
    class_sex_data = {
      'male': class_sex_mean['male'].tolist() if 'male' in class_sex_mean else [0,0,0],
      'female': class_sex_mean['female'].tolist() if 'female' in class_sex_mean else [0,0,0],
      'categories': ['1st Class', '2nd Class', '3rd Class']
    }
    
    # Age survival distribution
    age_bins = list(range(0, 81, 10))
    df_age = df.dropna(subset=['age'])
    died_age_counts, _ = np.histogram(df_age[df_age[target_col] == 0]['age'], bins=age_bins)
    survived_age_counts, _ = np.histogram(df_age[df_age[target_col] == 1]['age'], bins=age_bins)
    age_dist_data = {
        'bins': [f"{age_bins[i]}-{age_bins[i+1]}" for i in range(len(age_bins)-1)],
        'died': died_age_counts.tolist(),
        'survived': survived_age_counts.tolist()
    }
    
    # Embarkation Ports survival
    port_agg = df.groupby('embarked')[target_col].agg(['count', 'mean'])
    port_data = {
        'labels': [EMBARKED_MAP.get(k, k) for k in port_agg.index],
        'counts': port_agg['count'].tolist(),
        'rates': (port_agg['mean'] * 100).tolist()
    }
    
    # Family Size vs Survival
    fam_agg = df.groupby('family_size')[target_col].agg(['count', 'mean'])
    family_data = {
        'sizes': fam_agg.index.tolist(),
        'counts': fam_agg['count'].tolist(),
        'rates': (fam_agg['mean'] * 100).tolist()
    }
    
    # Pclass Distribution
    class_counts = df['pclass'].value_counts().sort_index().tolist()
    class_dist = {
        'labels': ['1st Class', '2nd Class', '3rd Class'],
        'counts': class_counts
    }
    
    # Fares (sorted list for box plot / distribution)
    fares_list = df['fare'].dropna().sort_values().tolist()

    # Gender survival rates
    gender_agg = df.groupby('sex')[target_col].agg(['count', 'mean'])
    gender_survival = {
        'labels': ['Female', 'Male'],
        'rates': [
            float(gender_agg.loc['female', 'mean'] * 100) if 'female' in gender_agg.index else 0,
            float(gender_agg.loc['male', 'mean'] * 100) if 'male' in gender_agg.index else 0,
        ]
    }

    # Age group survival rates
    def age_group_label(age):
        if age < 12: return 'Child'
        elif age < 18: return 'Teen'
        elif age < 60: return 'Adult'
        else: return 'Senior'
    df['_ag'] = df['age'].apply(age_group_label)
    ag_agg = df.groupby('_ag')[target_col].mean()
    age_group_rates = {
        'categories': ['Child', 'Teen', 'Adult', 'Senior'],
        'rates': [float(ag_agg.get(c, 0) * 100) for c in ['Child', 'Teen', 'Adult', 'Senior']]
    }
    
    # 6. EXPORT EVERYTHING
    assets = {
        'best_model': best_model_name,
        'impute_values': impute_maps,
        'encoders': {
            'sex': SEX_MAP,
            'embarked': EMBARKED_MAP,
            'title': TITLE_MAP,
            'deck': DECK_MAP,
            'family_type': FAMILY_TYPE_MAP
        },
        'scaler': scaler_params,
        'models': serialized_models,
        'metrics': models_metrics,
        'outliers': outliers_stats,
        'chart_data': {
            'class_sex': class_sex_data,
            'age_dist': age_dist_data,
            'ports': port_data,
            'family': family_data,
            'pclass_dist': class_dist,
            'fares': fares_list,
            'correlation': corr_matrix,
            'gender_survival': gender_survival,
            'age_group_rates': age_group_rates
        },
        'curves': charts_curves
    }
    
    with open('model_assets.json', 'w') as f:
        json.dump(assets, f, indent=2)
    print("Saved model_assets.json with all ML models and serialized assets.")
    
    # Generate clean passengers list for explorer and seeding
    # (Preserve their rich engineered details for offline and database seed)
    sample_indices = df.index
    passenger_list = []
    for idx in sample_indices:
        row = df.loc[idx]
        passenger_list.append({
            'passengerId': int(row['passengerid']),
            'name': str(row['name']),
            'pclass': int(row['pclass']),
            'sex': 'male' if row['sex'] == 'male' else 'female',
            'age': float(row['age']) if not pd.isna(row['age']) else impute_maps['global_median_age'],
            'sibsp': int(row['sibsp']),
            'parch': int(row['parch']),
            'ticket': str(row['ticket']),
            'fare': float(row['fare']) if not pd.isna(row['fare']) else impute_maps['global_median_fare'],
            'cabin': str(row['cabin']),
            'embarked': str(row['embarked']),
            'survived': int(row['survived'])
        })
        
    with open('passengers_sample.json', 'w') as f:
        json.dump(passenger_list, f, indent=2)
    print("Saved passengers_sample.json.")
    print("Model training pipeline completed successfully!")

if __name__ == '__main__':
    main()
