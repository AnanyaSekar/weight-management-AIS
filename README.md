# 🧬 Weight Management using Artificial Immune System (AIS)
 
> Classifying obesity levels using two bio-inspired AI algorithms — **CLONALG** and **AIRS** — applied to real-world health data.
 
![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square)
![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=flat-square&logo=kaggle)
![CLONALG](https://img.shields.io/badge/CLONALG-79.02%25-brightgreen?style=flat-square)
![AIRS](https://img.shields.io/badge/AIRS-76.66%25-green?style=flat-square)
 
---
 
## 🎯 Problem Statement
 
Obesity is a global health crisis affecting millions worldwide. Early and accurate classification of obesity levels can help healthcare providers intervene before conditions worsen. This project uses **bio-inspired Artificial Immune System (AIS) algorithms** to classify individuals into 7 obesity categories based on lifestyle and physical attributes — and compares two genuinely different AIS approaches.
 
---
 
## 💡 What Are AIS Algorithms?
 
Artificial Immune System (AIS) algorithms are inspired by how the **human immune system** recognizes and responds to threats. Just like immune cells learn to identify harmful pathogens, AIS algorithms learn to classify data patterns.
 
This project implements and compares two distinct AIS approaches:
 
| Algorithm | Biological Inspiration | Classification Strategy |
|---|---|---|
| **CLONALG** | Clonal Selection Theory — B-cells clone to match antigens | Finds the **single nearest neighbour** (1-NN) |
| **AIRS** | Memory B-cells recognizing antigens | Uses **K=3 nearest memory cells** with majority voting |
 
> The key difference: CLONALG commits to 1 nearest match while AIRS consults 3 memory cells and takes a majority vote — making them genuinely different algorithms with different results.
 
---
 
## 📊 Dataset
 
- **Source:** [Kaggle — Obesity Levels Dataset](https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels)
- **Total Samples:** 2,111
- **Features:** 16 (age, height, weight, gender, eating habits, physical activity, transport, etc.)
- **Test Samples:** 634
- **Training Samples:** 1,477
- **Target:** 7 obesity classification levels
 
### 🏷️ Obesity Classes
 
| Class | Label |
|---|---|
| 0 | Insufficient Weight |
| 1 | Normal Weight |
| 2 | Overweight Level I |
| 3 | Overweight Level II |
| 4 | Obesity Type I |
| 5 | Obesity Type II |
| 6 | Obesity Type III |
 
### Class Distribution
 
![Class Distribution](https://raw.githubusercontent.com/AnanyaSekar/weight-management-AIS/main/class_distribution%20(1).png)
 
---
 
## 🚀 Results
 
| Algorithm | Strategy | Correct | Total | Accuracy |
|---|---|---|---|---|
| **CLONALG** | 1-NN (Single nearest) | 501 | 634 | **79.02%** 🏆 |
| AIRS | 3-NN Majority Voting | 486 | 634 | 76.66% |
 
🏆 **Winner: CLONALG (79.02%)**
 
### Per-Class Performance (CLONALG)
 
| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Insufficient Weight | 0.79 | 0.84 | 0.82 |
| Normal Weight | 0.65 | 0.50 | 0.57 |
| Overweight Level I | 0.78 | 0.87 | 0.82 |
| Overweight Level II | 0.91 | 0.89 | 0.90 |
| Obesity Type I | 0.96 | 0.99 | **0.97** |
| Obesity Type II | 0.67 | 0.66 | 0.66 |
| Obesity Type III | 0.71 | 0.75 | 0.73 |
 
---
 
## 📈 Results Visualization
 
![Results](https://raw.githubusercontent.com/AnanyaSekar/weight-management-AIS/main/results_visualization%20(1).png)
 
---
 
## 🛠️ Tech Stack
 
| Layer | Technology |
|---|---|
| Language | Python 3.x |
| Data Processing | pandas, NumPy |
| Preprocessing | scikit-learn (LabelEncoder, MinMaxScaler) |
| Algorithms | Custom CLONALG & AIRS (built from scratch) |
| Evaluation | classification_report, confusion_matrix, cross_val_score |
| Visualization | matplotlib |
| Dataset | Kaggle Obesity Dataset |
 
---
 
## 📁 Project Structure
 
```
weight-management-AIS/
│
├── main.py                        # Complete CLONALG + AIRS implementation
├── obesity_dataset.csv            # Kaggle dataset (2111 samples)
├── results.csv                    # Detailed prediction results
├── results_visualization (1).png  # Accuracy + confusion matrix charts
├── class_distribution (1).png     # Dataset class balance chart
└── README.md                      # Project documentation
```
 
---
 
## ⚙️ How to Run
 
```bash
# 1. Clone the repository
git clone https://github.com/AnanyaSekar/weight-management-AIS.git
cd weight-management-AIS
 
# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib
 
# 3. Run the model
python main.py
```
 
Expected output:
```
✅ Dataset loaded! (2111 samples, 16 features, 7 classes)
🤖 Running CLONALG algorithm...
🤖 Running AIRS algorithm...
 
CLONALG (1-NN)       79.02%    501/634
AIRS (3-NN Vote)     76.66%    486/634
 
🏆 Winner: CLONALG
```
 
---
 
## 🔬 How It Works
 
```
📥 Load Kaggle Obesity Dataset (2111 samples)
        ↓
🔤 Label Encode categorical features
        ↓
📏 Normalize with MinMaxScaler (0–1 range)
        ↓
✂️  Stratified Train/Test Split (70% / 30%)
        ↓
    ┌─────────────────┐       ┌─────────────────┐
    │    CLONALG      │       │      AIRS        │
    │  1 nearest      │       │  3 nearest       │
    │  neighbour      │       │  memory cells    │
    │  (1-NN match)   │       │  majority vote   │
    └────────┬────────┘       └────────┬─────────┘
             │                         │
             ↓                         ↓
         79.02%                    76.66%
             │                         │
             └───────────┬─────────────┘
                         ↓
              📊 Compare + Visualize
                         ↓
              💾 Save results.csv
```
 
---
 
## 🔑 Key Insight
 
> CLONALG outperforms AIRS on this dataset because obesity classification benefits from finding the **single most similar** training sample rather than averaging across 3 neighbours — especially when class boundaries are distinct (e.g. Obesity Type I achieves 97% F1-score).
 
---
 
## 🔮 Future Improvements
 
- [ ] Implement true CLONALG cloning and hypermutation
- [ ] Add real AIRS memory cell evolution over training epochs
- [ ] Build a web interface for real-time obesity prediction
- [ ] Compare with traditional ML (Random Forest, SVM, XGBoost)
- [ ] Integrate with IBM watsonx.ai for cloud deployment
- [ ] Add SMOTE for handling class imbalance
 
---
 
## 🌍 Real-World Impact
 
- 🏥 Assists healthcare professionals in early obesity detection
- 📋 Automates manual classification using lifestyle data
- 🤖 Demonstrates bio-inspired computing in healthcare AI
- 🌱 Promotes preventive health through data-driven insights
 
---
 
## 👩‍💻 Author
 
**Ananya Sekar**
- 🎓 B.E. Computer Science — Bannari Amman Institute of Technology
- 💼 [LinkedIn](https://www.linkedin.com/in/ananya-sekar-93600834b)
- 🐙 [GitHub](https://github.com/AnanyaSekar)
- 📧 ananyasekar2806@gmail.com
