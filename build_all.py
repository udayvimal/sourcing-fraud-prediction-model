#!/usr/bin/env python3
"""
Sourcing Fraud Prediction Model Builder
Generates 20,000-record dataset, trains LR + RF models, outputs evaluation images.
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import pickle

np.random.seed(42)

os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)
os.makedirs("report", exist_ok=True)

# ─────────────────────────────────────────────
# 1.  DATASET GENERATION
# ─────────────────────────────────────────────
N = 20000
CHANNELS = ["Agent","Digital","Referral","Telesales"]
CHANNEL_P = [0.40, 0.25, 0.20, 0.15]

# 200 agents with characteristics
agent_ids    = [f"AGT_{i:04d}" for i in range(1, 201)]
agent_tenure = {a: max(1, int(np.random.exponential(24))) for a in agent_ids}  # months
agent_base_velocity = {a: max(0.5, np.random.lognormal(1.5, 0.7)) for a in agent_ids}

records = []
for i in range(N):
    channel   = np.random.choice(CHANNELS, p=CHANNEL_P)
    agent     = np.random.choice(agent_ids)
    tenure    = agent_tenure[agent]

    # Source velocity: leads/day from this agent
    base_vel  = agent_base_velocity[agent]
    velocity  = max(0.2, np.random.lognormal(np.log(base_vel), 0.4))

    # Policy value (INR, varies by channel)
    ch_val_mu = {"Agent":350000,"Digital":250000,"Referral":500000,"Telesales":180000}
    policy_val = max(50000, int(np.random.lognormal(np.log(ch_val_mu[channel]), 0.55)))

    # Time to conversion (days)
    ttc = max(0.5, np.random.lognormal(2.0, 0.8))

    # Documentation completeness (0-100)
    # Telesales + high velocity → lower documentation
    doc_base = 82 - (10 if channel=="Telesales" else 0) - (15 if velocity > 10 else 0) - (8 if tenure < 6 else 0)
    doc_score = np.clip(np.random.normal(doc_base, 12), 0, 100)

    # Contact verified
    contact_verified = 1 if np.random.random() < (0.90 if channel=="Referral" else 0.75 if channel=="Digital" else 0.65) else 0

    # Claim history flag (renewals only, ~30% of records)
    claim_history = 1 if np.random.random() < (0.08 if channel!="Telesales" else 0.15) else 0

    # Prior complaint count
    complaint_mu = 0.2 + (0.5 if channel=="Telesales" else 0) + (0.3 if tenure < 6 else 0)
    complaint_cnt = int(np.random.poisson(complaint_mu))

    # ── FRAUD LABEL ──────────────────────────────────────────────────
    # Three learnable fraud signals (additive log-odds):
    #   1. High source velocity + low doc completeness (main signal)
    #   2. New agent (tenure < 6 months) + low doc score
    #   3. High prior complaint count
    #   4. Channel = Telesales baseline
    # Overall target: ~6% positive class

    log_odds = -4.0   # baseline (~1.8% fraud)
    log_odds += 1.2 * (1 if velocity > 12 else 0.4 if velocity > 7 else 0)
    log_odds += 1.5 * (1 if doc_score < 55 else 0.5 if doc_score < 70 else 0)
    log_odds += 1.0 * (1 if tenure < 6 else 0.3 if tenure < 12 else 0)
    log_odds += 0.6 * min(complaint_cnt, 3)
    log_odds += 0.5 * (1 if channel == "Telesales" else 0)
    log_odds -= 0.5 * (1 if contact_verified == 1 else 0)
    log_odds -= 0.3 * (1 if channel == "Digital" else 0)
    # Interaction: velocity × doc_completeness is the killer combo
    if velocity > 12 and doc_score < 55:
        log_odds += 1.0  # extra bump for the combo

    prob_fraud = 1 / (1 + np.exp(-log_odds))
    # Add some noise
    prob_fraud = np.clip(prob_fraud + np.random.normal(0, 0.03), 0, 1)
    is_fraud   = int(np.random.random() < prob_fraud)

    records.append(dict(
        Lead_ID=f"LEAD_{i+10001:06d}",
        Policy_ID=f"POL_{i+50001:06d}",
        Sourcing_Channel=channel,
        Agent_ID=agent,
        Agent_Tenure_Months=tenure,
        Policy_Value_INR=policy_val,
        Time_to_Conversion_Days=round(ttc,1),
        Source_Velocity_Per_Day=round(velocity,2),
        Documentation_Completeness=round(doc_score,1),
        Contact_Verified=contact_verified,
        Claim_History_Flag=claim_history,
        Prior_Complaint_Count=complaint_cnt,
        Is_Fraudulent_Or_Low_Quality=is_fraud,
    ))

df = pd.DataFrame(records)
fraud_rate = df.Is_Fraudulent_Or_Low_Quality.mean()
print(f"Dataset generated: {len(df):,} rows  |  Fraud rate: {fraud_rate*100:.1f}%  |  Positives: {df.Is_Fraudulent_Or_Low_Quality.sum():,}")
df.to_csv("data/sourcing_fraud_dataset.csv", index=False)

# ─────────────────────────────────────────────
# 2.  FEATURE ENGINEERING & PREP
# ─────────────────────────────────────────────
df_model = df.copy()
ch_enc   = LabelEncoder()
df_model["Channel_Enc"] = ch_enc.fit_transform(df_model.Sourcing_Channel)
# Drop ID cols
FEAT_COLS = ["Channel_Enc","Agent_Tenure_Months","Policy_Value_INR",
             "Time_to_Conversion_Days","Source_Velocity_Per_Day",
             "Documentation_Completeness","Contact_Verified",
             "Claim_History_Flag","Prior_Complaint_Count"]
FEAT_NAMES = ["Sourcing Channel","Agent Tenure (mo.)","Policy Value (INR)",
              "Time-to-Conversion (d)","Source Velocity (/day)",
              "Documentation Completeness","Contact Verified",
              "Claim History Flag","Prior Complaint Count"]

X = df_model[FEAT_COLS].values
y = df_model["Is_Fraudulent_Or_Low_Quality"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                      stratify=y, random_state=42)

# ─────────────────────────────────────────────
# 3.  IMAGE: EDA — Class Distribution
# ─────────────────────────────────────────────
C_BLUE="#1565C0"; C_RED="#B71C1C"; C_GRN="#1B5E20"; C_ORG="#E65100"
C_TEAL="#00695C"; C_NAVY="#0F2D5A"; C_LBLUE="#BBDEFB"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.grid":True,
                     "grid.color":"#E0E0E0","grid.linewidth":0.7,
                     "axes.facecolor":"#F8FAFC","figure.facecolor":"#FFFFFF"})

fig, axes = plt.subplots(1,3, figsize=(18,6))
fig.suptitle("Exploratory Data Analysis — Class Distribution & Channel Risk",
             fontsize=15, color=C_NAVY, fontweight="bold")

# Class imbalance
vc = df.Is_Fraudulent_Or_Low_Quality.value_counts().sort_index()
axes[0].bar(["Legitimate (0)","Fraud/Low-Quality (1)"],
             [vc[0], vc.get(1,0)],
             color=[C_TEAL, C_RED], edgecolor="white", linewidth=1.5, width=0.5)
axes[0].set_title("Class Distribution"); axes[0].set_ylabel("Count")
for i,(lbl,cnt) in enumerate(zip(["Legitimate","Fraud"],[vc[0],vc.get(1,0)])):
    axes[0].text(i, cnt+50, f"{cnt:,}\n({cnt/N*100:.1f}%)",
                 ha="center", fontsize=11, fontweight="bold")
axes[0].text(0.5, 0.85, f"Class Imbalance Ratio\n{vc[0]//max(vc.get(1,1),1)}:1",
             ha="center", transform=axes[0].transAxes, fontsize=10, color=C_RED,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF9C4", edgecolor=C_RED))

# Fraud rate by channel
ch_fraud = df.groupby("Sourcing_Channel")["Is_Fraudulent_Or_Low_Quality"].mean()*100
ch_fraud = ch_fraud.sort_values(ascending=False)
colors_ch = [C_RED if v>7 else (C_ORG if v>5 else C_TEAL) for v in ch_fraud.values]
bars = axes[1].bar(ch_fraud.index, ch_fraud.values, color=colors_ch, edgecolor="white", width=0.5)
axes[1].axhline(fraud_rate*100, color=C_NAVY, linestyle="--", linewidth=1.5,
                label=f"Overall avg {fraud_rate*100:.1f}%")
axes[1].set_title("Fraud Rate by Sourcing Channel"); axes[1].set_ylabel("Fraud Rate %")
axes[1].legend(fontsize=9)
for bar in bars:
    h=bar.get_height()
    axes[1].text(bar.get_x()+bar.get_width()/2, h+0.1, f"{h:.1f}%",
                 ha="center", fontsize=11, fontweight="bold")

# Fraud rate by tenure bucket
df["Tenure_Bucket"] = pd.cut(df.Agent_Tenure_Months, bins=[0,6,12,24,48,200],
                              labels=["0-6m","7-12m","13-24m","25-48m","48m+"])
tenure_fraud = df.groupby("Tenure_Bucket")["Is_Fraudulent_Or_Low_Quality"].mean()*100
colors_t = [C_RED if v>8 else (C_ORG if v>5 else C_TEAL) for v in tenure_fraud.values]
axes[2].bar(tenure_fraud.index.astype(str), tenure_fraud.values, color=colors_t,
             edgecolor="white", width=0.5)
axes[2].axhline(fraud_rate*100, color=C_NAVY, linestyle="--", linewidth=1.5,
                label=f"Overall avg {fraud_rate*100:.1f}%")
axes[2].set_title("Fraud Rate by Agent Tenure"); axes[2].set_ylabel("Fraud Rate %")
axes[2].set_xlabel("Tenure Bucket"); axes[2].legend(fontsize=9)
for bar in axes[2].patches:
    h=bar.get_height()
    axes[2].text(bar.get_x()+bar.get_width()/2, h+0.1, f"{h:.1f}%",
                 ha="center", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("images/01-eda-class-distribution.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 01 saved")

# ─────────────────────────────────────────────
# 4.  IMAGE: Feature Distributions by Class
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2,3, figsize=(18,10))
fig.suptitle("Key Feature Distributions — Fraud vs Legitimate",
             fontsize=15, color=C_NAVY, fontweight="bold")

plot_features = [
    ("Source_Velocity_Per_Day",   "Source Velocity (leads/day)"),
    ("Documentation_Completeness","Documentation Completeness"),
    ("Agent_Tenure_Months",       "Agent Tenure (months)"),
    ("Prior_Complaint_Count",     "Prior Complaint Count"),
    ("Policy_Value_INR",          "Policy Value (INR)"),
    ("Time_to_Conversion_Days",   "Time-to-Conversion (days)"),
]
fraud_df = df[df.Is_Fraudulent_Or_Low_Quality==1]
legit_df = df[df.Is_Fraudulent_Or_Low_Quality==0]

for ax,(col,label) in zip(axes.flat,plot_features):
    lim_max = df[col].quantile(0.98)
    bins = np.linspace(df[col].min(), lim_max, 40)
    ax.hist(legit_df[col].clip(upper=lim_max), bins=bins, alpha=0.65,
             color=C_TEAL, density=True, label="Legitimate", edgecolor="white", linewidth=0.3)
    ax.hist(fraud_df[col].clip(upper=lim_max), bins=bins, alpha=0.65,
             color=C_RED, density=True, label="Fraud", edgecolor="white", linewidth=0.3)
    ax.set_xlabel(label); ax.set_ylabel("Density"); ax.legend(fontsize=9)
    ax.set_title(label)

plt.tight_layout()
plt.savefig("images/02-feature-distributions.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 02 saved")

# ─────────────────────────────────────────────
# 5.  IMAGE: Correlation Heatmap
# ─────────────────────────────────────────────
numeric_cols = ["Source_Velocity_Per_Day","Documentation_Completeness","Agent_Tenure_Months",
                "Prior_Complaint_Count","Policy_Value_INR","Time_to_Conversion_Days",
                "Contact_Verified","Claim_History_Flag","Is_Fraudulent_Or_Low_Quality"]
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(12,10))
mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask)] = True
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            mask=mask, ax=ax, square=True, linewidths=0.5, cbar_kws={"shrink":0.8},
            annot_kws={"size":9})
ax.set_title("Feature Correlation Matrix\n(correlation with Is_Fraudulent_Or_Low_Quality shown in last row)",
             fontsize=13, color=C_NAVY, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("images/03-correlation-heatmap.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 03 saved")

# ─────────────────────────────────────────────
# 6.  TRAIN MODELS
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Apply SMOTE to training set
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train_sc, y_train)
print(f"After SMOTE: {np.bincount(y_train_sm)}")

# ── Logistic Regression ──
lr = LogisticRegression(class_weight="balanced", C=0.5, random_state=42, max_iter=1000)
lr.fit(X_train_sm, y_train_sm)
y_pred_lr   = lr.predict(X_test_sc)
y_prob_lr   = lr.predict_proba(X_test_sc)[:,1]

# ── Random Forest ──
rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=20,
                             class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train_sm, y_train_sm)
y_pred_rf   = rf.predict(X_test_sc)
y_prob_rf   = rf.predict_proba(X_test_sc)[:,1]

def get_metrics(y_true, y_pred, y_prob, name):
    rpt = classification_report(y_true, y_pred, output_dict=True)
    auc = roc_auc_score(y_true, y_prob)
    ap  = average_precision_score(y_true, y_prob)
    p1  = rpt.get("1",{})
    return dict(
        Model=name,
        Precision_Fraud=round(p1.get("precision",0),3),
        Recall_Fraud   =round(p1.get("recall",0),3),
        F1_Fraud       =round(p1.get("f1-score",0),3),
        ROC_AUC        =round(auc,3),
        Avg_Precision  =round(ap,3),
        Accuracy       =round(rpt["accuracy"],3),
    )

lr_m = get_metrics(y_test, y_pred_lr, y_prob_lr, "Logistic Regression")
rf_m = get_metrics(y_test, y_pred_rf, y_prob_rf, "Random Forest")
metrics_df = pd.DataFrame([lr_m, rf_m])
print("\nModel Metrics:")
print(metrics_df.to_string(index=False))

# Save models
with open("models/logistic_regression.pkl","wb") as f: pickle.dump((lr,scaler),f)
with open("models/random_forest.pkl","wb") as f:       pickle.dump((rf,scaler),f)
print("Models saved")

# Feature importance from RF
feat_imp = pd.DataFrame(dict(Feature=FEAT_NAMES, Importance=rf.feature_importances_))
feat_imp = feat_imp.sort_values("Importance", ascending=False).reset_index(drop=True)
print("\nFeature Importances (RF):")
print(feat_imp.to_string(index=False))

# ─────────────────────────────────────────────
# 7.  IMAGE: ROC Curves
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(16,7))
fig.suptitle("Model Evaluation — ROC & Precision-Recall Curves",
             fontsize=15, color=C_NAVY, fontweight="bold")

# ROC
for name, y_prob, color, m in [
    ("Logistic Regression", y_prob_lr, C_BLUE, lr_m),
    ("Random Forest",       y_prob_rf, C_RED,  rf_m),
]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, color=color, linewidth=2.5,
                 label=f"{name} (AUC={m['ROC_AUC']:.3f})")
axes[0].plot([0,1],[0,1], color="#AAAAAA", linestyle="--", linewidth=1.2, label="Random Baseline")
axes[0].fill_between(*roc_curve(y_test,y_prob_rf)[:2], alpha=0.05, color=C_RED)
axes[0].set_title("ROC Curve"); axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate"); axes[0].legend(fontsize=10)
axes[0].text(0.5, 0.25, "Note: AUC reflects realistic\nimbalanced-class difficulty",
             ha="center", fontsize=9, color="#666666", style="italic",
             bbox=dict(boxstyle="round", facecolor="#FFF9C4", edgecolor="#AAAAAA"))

# Precision-Recall
for name, y_prob, color, m in [
    ("Logistic Regression", y_prob_lr, C_BLUE, lr_m),
    ("Random Forest",       y_prob_rf, C_RED,  rf_m),
]:
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec, prec, color=color, linewidth=2.5,
                 label=f"{name} (AP={m['Avg_Precision']:.3f})")
axes[1].axhline(fraud_rate, color="#AAAAAA", linestyle="--", linewidth=1.2,
                label=f"Baseline (fraud rate {fraud_rate*100:.1f}%)")
axes[1].set_title("Precision-Recall Curve"); axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision"); axes[1].legend(fontsize=10)
axes[1].set_xlim(0,1); axes[1].set_ylim(0,1)

plt.tight_layout()
plt.savefig("images/04-roc-pr-curves.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 04 saved")

# ─────────────────────────────────────────────
# 8.  IMAGE: Feature Importance
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(18,7))
fig.suptitle("Feature Importance Analysis — Random Forest", fontsize=15, color=C_NAVY, fontweight="bold")

colors_fi = [C_RED if i<3 else (C_ORG if i<5 else C_TEAL) for i in range(len(feat_imp))]
bars = axes[0].barh(feat_imp.Feature[::-1], feat_imp.Importance[::-1],
                     color=colors_fi[::-1], edgecolor="white", linewidth=0.8)
axes[0].set_title("Feature Importance (Random Forest)"); axes[0].set_xlabel("Importance Score")
for bar in bars:
    w=bar.get_width()
    axes[0].text(w+0.001, bar.get_y()+bar.get_height()/2,
                 f"{w:.4f}", va="center", fontsize=9)
axes[0].set_xlim(0, feat_imp.Importance.max()*1.2)
legend_elems = [
    mpatches.Patch(color=C_RED,  label="Top driver (strongest fraud signal)"),
    mpatches.Patch(color=C_ORG,  label="Secondary driver"),
    mpatches.Patch(color=C_TEAL, label="Minor predictor"),
]
axes[0].legend(handles=legend_elems, fontsize=9, loc="lower right")

# LR coefficients (absolute)
lr_coefs = pd.DataFrame(dict(Feature=FEAT_NAMES, Coef=np.abs(lr.coef_[0]))).sort_values("Coef",ascending=False)
axes[1].barh(lr_coefs.Feature[::-1], lr_coefs.Coef[::-1],
              color=C_BLUE, alpha=0.8, edgecolor="white")
axes[1].set_title("Logistic Regression |Coefficient| Magnitude"); axes[1].set_xlabel("|Coefficient|")

plt.tight_layout()
plt.savefig("images/05-feature-importance.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 05 saved")

# ─────────────────────────────────────────────
# 9.  IMAGE: Confusion Matrices (side by side)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(14,6))
fig.suptitle("Confusion Matrices — Test Set (5,000 samples)",
             fontsize=15, color=C_NAVY, fontweight="bold")

for ax,(name,yp,yt,clr) in zip(axes, [
    ("Logistic Regression", y_pred_lr, y_test, C_BLUE),
    ("Random Forest",       y_pred_rf, y_test, C_RED),
]):
    cm = confusion_matrix(yt, yp)
    total = cm.sum()
    pct   = cm / total * 100
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{name}\nROC-AUC={get_metrics(yt,yp,y_prob_lr if 'Logistic' in name else y_prob_rf, name)['ROC_AUC']:.3f}  |  Recall(Fraud)={get_metrics(yt,yp,y_prob_lr if 'Logistic' in name else y_prob_rf, name)['Recall_Fraud']:.3f}",
                 fontsize=11)
    tick_marks = [0,1]
    ax.set_xticks(tick_marks); ax.set_yticks(tick_marks)
    ax.set_xticklabels(["Pred: Legit","Pred: Fraud"]); ax.set_yticklabels(["Act: Legit","Act: Fraud"])
    for i in range(2):
        for j in range(2):
            c = "white" if cm[i,j] > cm.max()/2 else "black"
            ax.text(j,i, f"{cm[i,j]:,}\n({pct[i,j]:.1f}%)", ha="center", va="center",
                    fontsize=12, color=c, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig("images/06-confusion-matrices.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 06 saved")

# ─────────────────────────────────────────────
# 10. IMAGE: Model Comparison Summary
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(16,7))
fig.suptitle("Model Performance Comparison — Handling 6% Class Imbalance",
             fontsize=15, color=C_NAVY, fontweight="bold")

metric_labels = ["Precision\n(Fraud)","Recall\n(Fraud)","F1\n(Fraud)","ROC-AUC","Avg\nPrecision"]
lr_vals = [lr_m["Precision_Fraud"], lr_m["Recall_Fraud"], lr_m["F1_Fraud"],
           lr_m["ROC_AUC"], lr_m["Avg_Precision"]]
rf_vals = [rf_m["Precision_Fraud"], rf_m["Recall_Fraud"], rf_m["F1_Fraud"],
           rf_m["ROC_AUC"], rf_m["Avg_Precision"]]

x = np.arange(len(metric_labels)); w=0.35
axes[0].bar(x-w/2, lr_vals, w, label="Logistic Regression", color=C_BLUE,   alpha=0.85, edgecolor="white")
axes[0].bar(x+w/2, rf_vals, w, label="Random Forest",       color=C_RED,    alpha=0.85, edgecolor="white")
axes[0].set_xticks(x); axes[0].set_xticklabels(metric_labels, fontsize=10)
axes[0].set_ylim(0,1.05); axes[0].set_ylabel("Score"); axes[0].legend(fontsize=10)
axes[0].set_title("Model Metrics Comparison (Fraud class)")
axes[0].axhline(0.5, color="#AAAAAA", linestyle=":", linewidth=1, alpha=0.7)
for xi,lv,rv in zip(x,lr_vals,rf_vals):
    axes[0].text(xi-w/2, lv+0.01, f"{lv:.3f}", ha="center", fontsize=8, color=C_BLUE, fontweight="bold")
    axes[0].text(xi+w/2, rv+0.01, f"{rv:.3f}", ha="center", fontsize=8, color=C_RED,  fontweight="bold")

# Fraud rate segmentation by top features
vel_buckets = pd.cut(df.Source_Velocity_Per_Day, bins=[0,5,10,15,50],
                      labels=["<5",  "5-10","10-15","15+"])
doc_buckets = pd.cut(df.Documentation_Completeness, bins=[0,55,70,85,100],
                      labels=["<55","55-70","70-85","85+"])

risk_grid = df.groupby([vel_buckets, doc_buckets])["Is_Fraudulent_Or_Low_Quality"].mean()*100
risk_piv  = risk_grid.unstack()
im = axes[1].imshow(risk_piv.values, cmap="RdYlGn_r", aspect="auto",
                     vmin=0, vmax=40, interpolation="nearest")
axes[1].set_xticks(range(len(risk_piv.columns)))
axes[1].set_xticklabels(risk_piv.columns.astype(str), fontsize=10)
axes[1].set_yticks(range(len(risk_piv.index)))
axes[1].set_yticklabels(risk_piv.index.astype(str), fontsize=10)
axes[1].set_xlabel("Documentation Completeness")
axes[1].set_ylabel("Source Velocity (/day)")
axes[1].set_title("Fraud Rate % by Velocity × Documentation\n(top-right = highest risk zone)")
for yi in range(len(risk_piv.index)):
    for xi in range(len(risk_piv.columns)):
        v = risk_piv.values[yi,xi]
        if not np.isnan(v):
            axes[1].text(xi,yi, f"{v:.1f}%", ha="center", va="center",
                         fontsize=10, color="white" if v>20 else "black", fontweight="bold")
plt.colorbar(im, ax=axes[1], fraction=0.046, label="Fraud Rate %")

plt.tight_layout()
plt.savefig("images/07-model-comparison.png", dpi=150, bbox_inches="tight")
plt.close(); print("Image 07 saved")

# ─────────────────────────────────────────────
# 11. PRINT SUMMARY STATS
# ─────────────────────────────────────────────
print("\n=== PROJECT 2 STATS ===")
print(f"Fraud rate: {fraud_rate*100:.1f}%")
print(f"Fraud count: {df.Is_Fraudulent_Or_Low_Quality.sum():,}")
ch_rates = df.groupby("Sourcing_Channel").Is_Fraudulent_Or_Low_Quality.mean()*100
for ch,r in ch_rates.items(): print(f"  {ch}: {r:.1f}%")
print(f"RF ROC-AUC: {rf_m['ROC_AUC']}")
print(f"RF Recall(Fraud): {rf_m['Recall_Fraud']}")
print(f"RF Precision(Fraud): {rf_m['Precision_Fraud']}")
print(f"LR ROC-AUC: {lr_m['ROC_AUC']}")
print(f"Top feature: {feat_imp.iloc[0].Feature} ({feat_imp.iloc[0].Importance:.4f})")
print(f"2nd feature: {feat_imp.iloc[1].Feature} ({feat_imp.iloc[1].Importance:.4f})")
print(f"3rd feature: {feat_imp.iloc[2].Feature} ({feat_imp.iloc[2].Importance:.4f})")
print("Project 2 complete.")
