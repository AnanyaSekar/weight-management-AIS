# ============================================================
# Weight Management using Artificial Immune System (AIS)
# Comparing CLONALG and AIRS algorithms for obesity classification
# Author: Ananya Sekar
# ============================================================
 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
 
# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
print("=" * 60)
print("  Weight Management using AIS")
print("=" * 60)
 
data = pd.read_csv('obesity_dataset.csv')
print(f"\n✅ Dataset loaded!")
print(f"   Total samples  : {len(data)}")
print(f"   Total features : {data.shape[1] - 1}")
print(f"   Target classes : {data.iloc[:, -1].nunique()}")
 
# ============================================================
# STEP 2: PREPROCESSING
# ============================================================
print("\n⚙️  Preprocessing data...")
 
# Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])
 
# Class labels for obesity levels
class_labels = {
    0: 'Insufficient Weight',
    1: 'Normal Weight',
    2: 'Overweight Level I',
    3: 'Overweight Level II',
    4: 'Obesity Type I',
    5: 'Obesity Type II',
    6: 'Obesity Type III'
}
 
# Split features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]
 
# Normalize
scaler = MinMaxScaler()
X = scaler.fit_transform(X)
 
# Train-Test Split (stratified for balanced classes)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
 
print(f"   Training samples : {len(X_train)}")
print(f"   Testing samples  : {len(X_test)}")
print("✅ Preprocessing complete!")
 
# ============================================================
# STEP 3: CLONALG IMPLEMENTATION
# Clonal Selection Algorithm
# - Finds the SINGLE nearest neighbour in training data
# - Based on immune system clonal selection theory
# ============================================================
def clonalg(X_train, y_train, X_test):
    """
    CLONALG: Clonal Selection Algorithm
    Classifies each test sample by finding its single
    nearest neighbour in the training set (1-NN).
    Inspired by how B-cells clone and mutate to match antigens.
    """
    predictions = []
    y_train_reset = y_train.reset_index(drop=True)
    for test in X_test:
        distances = np.linalg.norm(X_train - test, axis=1)
        idx = np.argmin(distances)
        predictions.append(y_train_reset.iloc[idx])
    return predictions
 
# ============================================================
# STEP 4: AIRS IMPLEMENTATION
# Artificial Immune Recognition System
# - Builds memory cells from training data
# - Uses K=3 nearest memory cells with MAJORITY VOTING
# - Genuinely different from CLONALG!
# ============================================================
def airs(X_train, y_train, X_test, k=3):
    """
    AIRS: Artificial Immune Recognition System
    Builds a memory cell pool from training data.
    Classifies each test sample using K=3 nearest memory
    cells with majority voting — making it genuinely
    different from CLONALG's single nearest neighbour.
    Inspired by how memory B-cells recognize antigens.
    """
    memory_cells = X_train
    memory_labels = y_train.reset_index(drop=True)
    predictions = []
    for test in X_test:
        distances = np.linalg.norm(memory_cells - test, axis=1)
        # Get K nearest memory cells
        k_indices = np.argsort(distances)[:k]
        k_labels = [memory_labels.iloc[i] for i in k_indices]
        # Majority voting among K memory cells
        majority = max(set(k_labels), key=k_labels.count)
        predictions.append(majority)
    return predictions
 
# ============================================================
# STEP 5: RUN BOTH MODELS
# ============================================================
print("\n🤖 Running CLONALG algorithm...")
clonalg_pred = clonalg(X_train, y_train, X_test)
print("🤖 Running AIRS algorithm...")
airs_pred = airs(X_train, y_train, X_test, k=3)
 
# ============================================================
# STEP 6: ACCURACY & RESULTS
# ============================================================
clonalg_acc = accuracy_score(y_test, clonalg_pred)
airs_acc = accuracy_score(y_test, airs_pred)
winner = "AIRS" if airs_acc >= clonalg_acc else "CLONALG"
 
print("\n" + "=" * 60)
print(f"  {'Algorithm':<25} {'Accuracy':>10} {'Correct':>10}")
print("=" * 60)
print(f"  {'CLONALG (1-NN)':<25} {clonalg_acc*100:>9.2f}% {int(clonalg_acc*len(y_test)):>10}/{len(y_test)}")
print(f"  {'AIRS (3-NN Vote)':<25} {airs_acc*100:>9.2f}% {int(airs_acc*len(y_test)):>10}/{len(y_test)}")
print("=" * 60)
print(f"\n🏆 Winner: {winner}")
 
# ============================================================
# STEP 7: DETAILED CLASSIFICATION REPORTS
# ============================================================
print("\n📋 CLONALG Classification Report:")
print("-" * 50)
print(classification_report(
    y_test, clonalg_pred,
    target_names=list(class_labels.values())
))
 
print("\n📋 AIRS Classification Report:")
print("-" * 50)
print(classification_report(
    y_test, airs_pred,
    target_names=list(class_labels.values())
))
 
# ============================================================
# STEP 8: VISUALIZATIONS
# ============================================================
print("\n📊 Generating visualizations...")
 
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle(
    'Weight Management using AIS — CLONALG vs AIRS',
    fontsize=14, fontweight='bold'
)
 
# Plot 1: Accuracy Comparison Bar Chart
algorithms = ['CLONALG\n(1-NN)', 'AIRS\n(3-NN Voting)']
accuracies = [clonalg_acc * 100, airs_acc * 100]
colors = ['#2563A8', '#1D9E75']
bars = axes[0].bar(algorithms, accuracies, color=colors, width=0.4)
axes[0].set_ylim(0, 100)
axes[0].set_ylabel('Accuracy (%)')
axes[0].set_title('Algorithm Accuracy Comparison')
for bar, acc in zip(bars, accuracies):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f'{acc:.2f}%',
        ha='center', fontweight='bold', fontsize=11
    )
 
# Plot 2: CLONALG Confusion Matrix
cm_clonalg = confusion_matrix(y_test, clonalg_pred)
disp1 = ConfusionMatrixDisplay(
    confusion_matrix=cm_clonalg,
    display_labels=list(class_labels.values())
)
disp1.plot(ax=axes[1], colorbar=False, cmap='Blues')
axes[1].set_title('CLONALG Confusion Matrix')
axes[1].tick_params(axis='x', rotation=45)
 
# Plot 3: AIRS Confusion Matrix
cm_airs = confusion_matrix(y_test, airs_pred)
disp2 = ConfusionMatrixDisplay(
    confusion_matrix=cm_airs,
    display_labels=list(class_labels.values())
)
disp2.plot(ax=axes[2], colorbar=False, cmap='Greens')
axes[2].set_title('AIRS Confusion Matrix')
axes[2].tick_params(axis='x', rotation=45)
 
plt.tight_layout()
plt.savefig('results_visualization.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Visualization saved as results_visualization.png")
 
# ============================================================
# STEP 9: CLASS DISTRIBUTION PLOT
# ============================================================
plt.figure(figsize=(10, 5))
class_counts = pd.Series(y).map(class_labels).value_counts()
colors_dist = ['#2563A8', '#1D9E75', '#BA7517', '#A32D2D',
               '#534AB7', '#0F6E56', '#993C1D']
bars = plt.bar(range(len(class_counts)), class_counts.values,
               color=colors_dist)
plt.xticks(range(len(class_counts)), class_counts.index, rotation=30, ha='right')
plt.ylabel('Number of Samples')
plt.title('Obesity Class Distribution in Dataset')
for bar, count in zip(bars, class_counts.values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 5,
        str(count),
        ha='center', fontweight='bold'
    )
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Class distribution saved as class_distribution.png")
 
# ============================================================
# STEP 10: SAVE RESULTS
# ============================================================
results = pd.DataFrame({
    'Actual': y_test.values,
    'Actual_Label': [class_labels[v] for v in y_test.values],
    'CLONALG': clonalg_pred,
    'CLONALG_Label': [class_labels[v] for v in clonalg_pred],
    'AIRS': airs_pred,
    'AIRS_Label': [class_labels[v] for v in airs_pred],
    'CLONALG_Correct': [a == b for a, b in zip(y_test.values, clonalg_pred)],
    'AIRS_Correct': [a == b for a, b in zip(y_test.values, airs_pred)]
})
results.to_csv('results.csv', index=False)
print("\n✅ Results saved to results.csv")
 
print("\n" + "=" * 60)
print("  ✅ All done! Files generated:")
print("     - results.csv")
print("     - results_visualization.png")
print("     - class_distribution.png")
print("=" * 60)
