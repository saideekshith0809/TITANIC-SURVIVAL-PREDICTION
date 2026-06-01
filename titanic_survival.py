import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────
# Using seaborn's built-in Titanic dataset (same as Kaggle version)
# To use your own CSV: df = pd.read_csv('Titanic-Dataset.csv')
df = sns.load_dataset('titanic')
print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────
# Drop leaky / high-cardinality columns
df = df.drop(columns=['class', 'who', 'adult_male', 'deck',
                       'embark_town', 'alive', 'alone'])

# Impute missing values
df['age']      = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['fare']     = df['fare'].fillna(df['fare'].median())

# Encode categorical features
df['sex']      = LabelEncoder().fit_transform(df['sex'])       # male=1, female=0
df['embarked'] = LabelEncoder().fit_transform(df['embarked'])  # C=0, Q=1, S=2

# New features
df['family_size'] = df['sibsp'] + df['parch']
df['is_alone']    = (df['family_size'] == 0).astype(int)
df['age_band']    = pd.cut(df['age'],  bins=[0,12,18,35,60,100],
                            labels=[0,1,2,3,4]).astype(int)
df['fare_band']   = pd.qcut(df['fare'], q=4, labels=[0,1,2,3]).astype(int)

print("\nFeatures used:", df.drop('survived', axis=1).columns.tolist())

# ── 3. TRAIN / TEST SPLIT ────────────────────────────────────────────────
X = df.drop('survived', axis=1)
y = df['survived']

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ── 4. TRAIN MULTIPLE MODELS ─────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=500),
    'Decision Tree':       DecisionTreeClassifier(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, random_state=42),
    'SVM':                 SVC(probability=True, random_state=42),
}

results = {}
print("\n-- Model Results --------------------------------------------------")
for name, model in models.items():
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    results[name] = {
        'cv_mean': cv_scores.mean(),
        'cv_std':  cv_scores.std(),
        'test_acc': accuracy_score(y_test, y_pred),
        'roc_auc':  roc_auc_score(y_test, y_prob),
        'model':    model,
        'y_pred':   y_pred,
    }
    print(f"{name:22s} | CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}"
          f" | Test={accuracy_score(y_test,y_pred):.4f}"
          f" | AUC={roc_auc_score(y_test,y_prob):.4f}")

# Best model by ROC-AUC
best_name = max(results, key=lambda k: results[k]['roc_auc'])
print(f"\n[Best Model] Best model: {best_name} (AUC={results[best_name]['roc_auc']:.4f})")
print("\nClassification Report:")
print(classification_report(y_test, results[best_name]['y_pred']))

# ── 5. VISUALIZATIONS ────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Titanic Survival Prediction — Model Analysis',
             fontsize=16, fontweight='bold', y=1.01)

orig = sns.load_dataset('titanic')

# (a) Survival rate by class & gender
ax = axes[0, 0]
ct = orig.groupby(['pclass', 'sex'])['survived'].mean().unstack()
ct.plot(kind='bar', ax=ax, color=['#e05c7a', '#4a90d9'], edgecolor='white')
ax.set_title('Survival Rate by Class & Gender', fontweight='bold')
ax.set_xlabel('Passenger Class'); ax.set_ylabel('Survival Rate')
ax.set_xticklabels(['1st', '2nd', '3rd'], rotation=0)
ax.legend(title='Gender'); ax.set_ylim(0, 1)
for p in ax.patches:
    ax.annotate(f'{p.get_height():.2f}',
                (p.get_x() + p.get_width() / 2, p.get_height() + 0.01),
                ha='center', fontsize=8)

# (b) Age distribution by survival
ax = axes[0, 1]
orig[orig['survived'] == 0]['age'].dropna().hist(
    bins=30, ax=ax, alpha=0.6, color='#e05c7a', label='Did not survive')
orig[orig['survived'] == 1]['age'].dropna().hist(
    bins=30, ax=ax, alpha=0.6, color='#4a90d9', label='Survived')
ax.set_title('Age Distribution by Survival', fontweight='bold')
ax.set_xlabel('Age'); ax.set_ylabel('Count'); ax.legend()

# (c) Model comparison (accuracy vs AUC)
ax = axes[0, 2]
names = list(results.keys())
accs  = [results[n]['test_acc'] for n in names]
aucs  = [results[n]['roc_auc']  for n in names]
x = np.arange(len(names))
b1 = ax.bar(x - 0.2, accs, 0.35, label='Accuracy', color='#4a90d9', alpha=0.85)
b2 = ax.bar(x + 0.2, aucs, 0.35, label='ROC-AUC',  color='#e05c7a', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=8)
ax.set_ylim(0.7, 1.0); ax.set_title('Model Comparison', fontweight='bold'); ax.legend()
for b in b1: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f'{b.get_height():.3f}', ha='center', fontsize=7)
for b in b2: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f'{b.get_height():.3f}', ha='center', fontsize=7)

# (d) Confusion matrix for best model
ax = axes[1, 0]
cm = confusion_matrix(y_test, results[best_name]['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Not Survived', 'Survived'],
            yticklabels=['Not Survived', 'Survived'])
ax.set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')

# (e) Feature importances from Random Forest
ax = axes[1, 1]
rf = results['Random Forest']['model']
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
importances.plot(kind='barh', ax=ax, color='#4a90d9', edgecolor='white')
ax.set_title('Feature Importances (Random Forest)', fontweight='bold')
ax.set_xlabel('Importance')

# (f) 5-fold CV accuracy with error bars
ax = axes[1, 2]
cv_means = [results[n]['cv_mean'] for n in names]
cv_stds  = [results[n]['cv_std']  for n in names]
colors   = ['#e05c7a' if n == best_name else '#4a90d9' for n in names]
ax.barh(names, cv_means, xerr=cv_stds, color=colors, alpha=0.85, capsize=5)
ax.set_xlim(0.7, 0.9)
ax.set_title('5-Fold CV Accuracy (mean ± std)', fontweight='bold')
ax.set_xlabel('CV Accuracy')
for i, (m, s) in enumerate(zip(cv_means, cv_stds)):
    ax.text(m + s + 0.002, i, f'{m:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('titanic_analysis.png', dpi=150, bbox_inches='tight')
print("\nPlot saved as titanic_analysis.png")
