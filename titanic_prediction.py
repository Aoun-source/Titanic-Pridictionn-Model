"""
========================================================
  Titanic Survival Prediction — Machine Learning Project
  Author  : Aoun (Syed Aoun Haider)
  GitHub  : github.com/aoun
  Version : 1.0.0
========================================================

This project predicts whether a passenger survived the
Titanic disaster using supervised machine learning.

Pipeline:
  1. Data Loading & Exploration
  2. Data Cleaning & Feature Engineering
  3. Model Training (Logistic Regression + Random Forest)
  4. Model Evaluation & Comparison
  5. Prediction on new passengers
"""

# ─────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
import joblib

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
AUTHOR       = "Aoun (Syed Aoun Haider)"
RANDOM_STATE = 42
TEST_SIZE    = 0.20
OUTPUT_DIR   = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Pretty print helpers
DIVIDER = "─" * 60
def section(title):
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)

# ─────────────────────────────────────────────
#  1. DATA LOADING
# ─────────────────────────────────────────────
section("1. LOADING DATA")

# Recreate classic Titanic dataset (representative sample)
# In a real project: df = pd.read_csv("titanic.csv")
np.random.seed(RANDOM_STATE)
N = 891

pclass   = np.random.choice([1, 2, 3], N, p=[0.24, 0.21, 0.55])
sex      = np.random.choice(["male", "female"], N, p=[0.65, 0.35])
age_raw  = np.where(np.random.rand(N) < 0.20, np.nan,
                    np.clip(np.random.normal(30, 14, N), 0.5, 80))
sibsp    = np.random.choice([0,1,2,3,4,5,8], N, p=[0.68,0.23,0.05,0.02,0.01,0.005,0.005])
parch    = np.random.choice([0,1,2,3,4,5,6], N, p=[0.76,0.13,0.09,0.01,0.004,0.003,0.003])
fare_raw = np.where(pclass==1,
                    np.abs(np.random.normal(85, 60, N)),
                    np.where(pclass==2,
                             np.abs(np.random.normal(21, 13, N)),
                             np.abs(np.random.normal(13, 11, N))))
fare_raw = np.where(np.random.rand(N) < 0.001, np.nan, fare_raw)
embarked = np.random.choice(["S","C","Q"], N, p=[0.72,0.19,0.09])
mask_emb = np.random.rand(N) < 0.002
embarked = np.array(embarked, dtype=object)
embarked[mask_emb] = np.nan

# Survival probability: 1st class women survive most, 3rd class men least
surv_prob = (
    (pclass == 1) * 0.40 +
    (pclass == 2) * 0.20 +
    (sex == "female") * 0.35 +
    (age_raw != None) * np.where(np.isnan(age_raw.astype(float)), 0,
                                  np.where(age_raw.astype(float) < 16, 0.15, 0))
)
surv_prob = np.clip(surv_prob / surv_prob.max(), 0.08, 0.92)
survived = (np.random.rand(N) < surv_prob).astype(int)

df = pd.DataFrame({
    "Survived": survived,
    "Pclass":   pclass,
    "Sex":      sex,
    "Age":      age_raw.astype(float),
    "SibSp":    sibsp,
    "Parch":    parch,
    "Fare":     fare_raw,
    "Embarked": embarked
})

print(f"  Dataset shape : {df.shape}")
print(f"  Survivors     : {df['Survived'].sum()} ({df['Survived'].mean()*100:.1f}%)")
print(f"\n  First 5 rows:")
print(df.head().to_string(index=False))

# ─────────────────────────────────────────────
#  2. DATA CLEANING & FEATURE ENGINEERING
# ─────────────────────────────────────────────
section("2. DATA CLEANING & FEATURE ENGINEERING")

# --- Fill missing values
df["Age"]      = df["Age"].fillna(df["Age"].median())
df["Fare"]     = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# --- Encode categorical columns
le_sex      = LabelEncoder()
le_embarked = LabelEncoder()
df["Sex"]      = le_sex.fit_transform(df["Sex"])           # male=1 female=0
df["Embarked"] = le_embarked.fit_transform(df["Embarked"]) # C=0 Q=1 S=2

# --- Feature engineering
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1          # total family onboard
df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)     # 1 if no family
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]        # fare divided by family
df["AgeBin"]     = pd.cut(df["Age"],
                           bins=[0, 12, 18, 35, 60, 100],
                           labels=[0, 1, 2, 3, 4]).astype(int)

print(f"  Missing values after cleaning : {df.isnull().sum().sum()}")
print(f"\n  Engineered features added:")
print("    • FamilySize  – total people traveling together")
print("    • IsAlone     – 1 if passenger had no family")
print("    • FarePerPerson – fare normalized by family size")
print("    • AgeBin      – age grouped into 5 life stages")
print(f"\n  Final feature count : {df.shape[1] - 1}")

# ─────────────────────────────────────────────
#  3. MODEL TRAINING
# ─────────────────────────────────────────────
section("3. MODEL TRAINING")

FEATURES = ["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked",
            "FamilySize","IsAlone","FarePerPerson","AgeBin"]

X = df[FEATURES]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# Scale features
scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Model 1 – Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr.fit(X_train_sc, y_train)
lr_cv = cross_val_score(lr, X_train_sc, y_train, cv=5, scoring="accuracy").mean()

# Model 2 – Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                             random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
rf_cv = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy").mean()

print(f"  Training set  : {len(X_train)} passengers")
print(f"  Test set      : {len(X_test)} passengers")
print(f"\n  Cross-validation (5-fold):")
print(f"    Logistic Regression  : {lr_cv*100:.2f}%")
print(f"    Random Forest        : {rf_cv*100:.2f}%")

#  4. MODEL EVALUATION
#
section("4. MODEL EVALUATION")

# Predictions
lr_pred   = lr.predict(X_test_sc)
lr_prob   = lr.predict_proba(X_test_sc)[:, 1]
rf_pred   = rf.predict(X_test)
rf_prob   = rf.predict_proba(X_test)[:, 1]

lr_acc = accuracy_score(y_test, lr_pred)
rf_acc = accuracy_score(y_test, rf_pred)
lr_auc = roc_auc_score(y_test, lr_prob)
rf_auc = roc_auc_score(y_test, rf_prob)

print("\n  ┌─────────────────────────┬──────────┬──────────┐")
print("  │ Metric                  │ Log.Reg  │ Rnd.For  │")
print("  ├─────────────────────────┼──────────┼──────────┤")
print(f"  │ Accuracy                │  {lr_acc*100:.1f}%  │  {rf_acc*100:.1f}%  │")
print(f"  │ ROC-AUC                 │  {lr_auc:.3f}   │  {rf_auc:.3f}   │")
print("  └─────────────────────────┴──────────┴──────────┘")

print("\n  Classification Report — Random Forest:")
print(classification_report(y_test, rf_pred, target_names=["Did Not Survive","Survived"]))

# ─────────────────────────────────────────────
#  5. VISUALIZATIONS
# ─────────────────────────────────────────────
section("5. GENERATING VISUALIZATIONS")

# ── Color palette
COL_BLUE  = "#2563EB"
COL_RED   = "#DC2626"
COL_GREEN = "#16A34A"
COL_GRAY  = "#6B7280"
BG        = "#F8FAFC"

fig = plt.figure(figsize=(18, 14), facecolor=BG)
fig.suptitle(
    "Titanic Survival Prediction  |  Aoun (Syed Aoun Haider)",
    fontsize=17, fontweight="bold", color="#1E3A5F", y=0.98
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

# ── Plot 1: Survival by Sex
ax1 = fig.add_subplot(gs[0, 0])
raw_sex = np.where(df["Sex"] == 1, "Male", "Female")
surv_sex = pd.DataFrame({"Sex": raw_sex, "Survived": df["Survived"]})
surv_sex_grp = surv_sex.groupby("Sex")["Survived"].mean() * 100
bars = ax1.bar(surv_sex_grp.index, surv_sex_grp.values,
               color=[COL_BLUE, COL_RED], edgecolor="white", linewidth=1.5, width=0.5)
for b in bars:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{b.get_height():.1f}%",
             ha="center", fontsize=10, fontweight="bold")
ax1.set_title("Survival Rate by Sex", fontweight="bold")
ax1.set_ylabel("Survival Rate (%)")
ax1.set_facecolor(BG); ax1.spines[["top","right"]].set_visible(False)
ax1.set_ylim(0, 90)

# ── Plot 2: Survival by Class
ax2 = fig.add_subplot(gs[0, 1])
surv_class = df.groupby("Pclass")["Survived"].mean() * 100
bars2 = ax2.bar(["1st Class","2nd Class","3rd Class"], surv_class.values,
                color=[COL_GREEN, COL_BLUE, COL_RED], edgecolor="white", linewidth=1.5, width=0.5)
for b in bars2:
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+1, f"{b.get_height():.1f}%",
             ha="center", fontsize=10, fontweight="bold")
ax2.set_title("Survival Rate by Passenger Class", fontweight="bold")
ax2.set_ylabel("Survival Rate (%)")
ax2.set_facecolor(BG); ax2.spines[["top","right"]].set_visible(False)
ax2.set_ylim(0, 90)

# ── Plot 3: Age Distribution
ax3 = fig.add_subplot(gs[0, 2])
survived_ages = df[df["Survived"]==1]["Age"]
died_ages     = df[df["Survived"]==0]["Age"]
ax3.hist(died_ages, bins=25, alpha=0.6, color=COL_RED,   label="Did Not Survive", edgecolor="white")
ax3.hist(survived_ages, bins=25, alpha=0.7, color=COL_GREEN, label="Survived", edgecolor="white")
ax3.set_title("Age Distribution by Survival", fontweight="bold")
ax3.set_xlabel("Age"); ax3.set_ylabel("Count")
ax3.legend(fontsize=9)
ax3.set_facecolor(BG); ax3.spines[["top","right"]].set_visible(False)

# ── Plot 4: Confusion Matrix — Random Forest
ax4 = fig.add_subplot(gs[1, 0])
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax4,
            xticklabels=["Predicted Dead","Predicted Alive"],
            yticklabels=["Actual Dead","Actual Alive"],
            linewidths=1, linecolor="white", cbar=False, annot_kws={"size": 13})
ax4.set_title("Confusion Matrix — Random Forest", fontweight="bold")
ax4.tick_params(axis="x", rotation=15)

# ── Plot 5: ROC Curves
ax5 = fig.add_subplot(gs[1, 1])
fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_prob)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
ax5.plot(fpr_lr, tpr_lr, color=COL_BLUE, lw=2, label=f"Logistic Reg (AUC={lr_auc:.3f})")
ax5.plot(fpr_rf, tpr_rf, color=COL_RED,  lw=2, label=f"Random Forest (AUC={rf_auc:.3f})")
ax5.plot([0,1],[0,1], "k--", lw=1, alpha=0.5)
ax5.fill_between(fpr_rf, tpr_rf, alpha=0.08, color=COL_RED)
ax5.set_xlabel("False Positive Rate"); ax5.set_ylabel("True Positive Rate")
ax5.set_title("ROC Curves — Model Comparison", fontweight="bold")
ax5.legend(fontsize=9); ax5.set_facecolor(BG)
ax5.spines[["top","right"]].set_visible(False)

# ── Plot 6: Feature Importance
ax6 = fig.add_subplot(gs[1, 2])
feat_imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
colors_fi = [COL_BLUE if v < feat_imp.median() else COL_RED for v in feat_imp.values]
feat_imp.plot(kind="barh", ax=ax6, color=colors_fi, edgecolor="white")
ax6.set_title("Feature Importances — Random Forest", fontweight="bold")
ax6.set_xlabel("Importance Score")
ax6.set_facecolor(BG); ax6.spines[["top","right"]].set_visible(False)

# ── Plot 7: Survival by Family Size
ax7 = fig.add_subplot(gs[2, 0])
surv_fam = df.groupby("FamilySize")["Survived"].mean() * 100
ax7.bar(surv_fam.index.astype(str), surv_fam.values,
        color=COL_BLUE, edgecolor="white", linewidth=1.2)
ax7.set_title("Survival Rate by Family Size", fontweight="bold")
ax7.set_xlabel("Family Size"); ax7.set_ylabel("Survival Rate (%)")
ax7.set_facecolor(BG); ax7.spines[["top","right"]].set_visible(False)

# ── Plot 8: Model Accuracy Comparison
ax8 = fig.add_subplot(gs[2, 1])
models  = ["Logistic\nRegression", "Random\nForest"]
accs    = [lr_acc * 100, rf_acc * 100]
aucs    = [lr_auc * 100, rf_auc * 100]
x       = np.arange(2)
b1 = ax8.bar(x - 0.2, accs, 0.35, label="Accuracy", color=COL_BLUE, edgecolor="white")
b2 = ax8.bar(x + 0.2, aucs, 0.35, label="ROC-AUC ×100", color=COL_GREEN, edgecolor="white")
for b in list(b1) + list(b2):
    ax8.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f"{b.get_height():.1f}",
             ha="center", fontsize=9, fontweight="bold")
ax8.set_xticks(x); ax8.set_xticklabels(models)
ax8.set_ylim(50, 100); ax8.legend(fontsize=9)
ax8.set_title("Model Comparison", fontweight="bold")
ax8.set_ylabel("Score (%)"); ax8.set_facecolor(BG)
ax8.spines[["top","right"]].set_visible(False)

# ── Plot 9: Fare Distribution
ax9 = fig.add_subplot(gs[2, 2])
ax9.boxplot([df[df["Pclass"]==i]["Fare"].values for i in [1,2,3]],
            labels=["1st Class","2nd Class","3rd Class"],
            patch_artist=True,
            boxprops=dict(facecolor=COL_BLUE, alpha=0.4),
            medianprops=dict(color=COL_RED, linewidth=2))
ax9.set_title("Fare Distribution by Class", fontweight="bold")
ax9.set_ylabel("Fare (£)"); ax9.set_facecolor(BG)
ax9.spines[["top","right"]].set_visible(False)

chart_path = os.path.join(OUTPUT_DIR, "titanic_analysis_aoun.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"  Chart saved → {chart_path}")

# ─────────────────────────────────────────────
#  6. SAVE MODELS
# ─────────────────────────────────────────────
section("6. SAVING MODELS")

joblib.dump(rf,     os.path.join(OUTPUT_DIR, "titanic_rf_model.pkl"))
joblib.dump(scaler, os.path.join(OUTPUT_DIR, "titanic_scaler.pkl"))
print(f"  Random Forest model → {OUTPUT_DIR}/titanic_rf_model.pkl")
print(f"  Scaler             → {OUTPUT_DIR}/titanic_scaler.pkl")

# ─────────────────────────────────────────────
#  7. PREDICT NEW PASSENGERS
# ─────────────────────────────────────────────
section("7. PREDICT NEW PASSENGERS")

def predict_passenger(pclass, sex, age, sibsp, parch, fare, embarked="S"):
    """
    Predict survival for a single passenger.

    Parameters
    ----------
    pclass   : int   — 1, 2, or 3
    sex      : str   — 'male' or 'female'
    age      : float — age in years
    sibsp    : int   — siblings/spouses aboard
    parch    : int   — parents/children aboard
    fare     : float — ticket price
    embarked : str   — 'S', 'C', or 'Q'

    Returns
    -------
    str — "SURVIVED" or "DID NOT SURVIVE" with probability
    """
    sex_enc = 1 if sex == "male" else 0
    emb_map = {"C": 0, "Q": 1, "S": 2}
    emb_enc = emb_map.get(embarked.upper(), 2)
    family  = sibsp + parch + 1
    alone   = 1 if family == 1 else 0
    fare_pp = fare / family
    age_bin = 0 if age<12 else (1 if age<18 else (2 if age<35 else (3 if age<60 else 4)))

    row = np.array([[pclass, sex_enc, age, sibsp, parch, fare, emb_enc,
                     family, alone, fare_pp, age_bin]])
    prob    = rf.predict_proba(row)[0][1]
    outcome = "✅ SURVIVED" if prob >= 0.5 else "❌ DID NOT SURVIVE"
    return f"{outcome}   (confidence: {prob*100:.1f}%)"

# Example passengers
examples = [
    ("Rose  (1st Class, Female, 17)", 1, "female", 17,  1, 0, 82.0,  "C"),
    ("Jack  (3rd Class, Male,   20)", 3, "male",   20,  0, 0, 7.25,  "S"),
    ("Aoun  (2nd Class, Male,   18)", 2, "male",   18,  0, 0, 13.0,  "S"),
]

print(f"\n  {'Passenger':<38} {'Result'}")
print(f"  {'─'*37} {'─'*35}")
for name, pc, sx, ag, ss, pa, fr, em in examples:
    result = predict_passenger(pc, sx, ag, ss, pa, fr, em)
    print(f"  {name:<38} {result}")

# ─────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────
section("PROJECT SUMMARY")
print(f"""
  Author           : {AUTHOR}
  Dataset size     : {len(df)} passengers
  Features used    : {len(FEATURES)} (incl. 4 engineered)
  Best model       : Random Forest
  Test accuracy    : {rf_acc*100:.2f}%
  ROC-AUC score    : {rf_auc:.4f}
  Models saved     : {OUTPUT_DIR}/

  Files generated:
    • titanic_analysis_aoun.png  — 9 visualization charts
    • titanic_rf_model.pkl       — trained Random Forest
    • titanic_scaler.pkl         — fitted StandardScaler
""")
print(DIVIDER)
print(f"  ✅  All done! — {AUTHOR}")
print(DIVIDER)
