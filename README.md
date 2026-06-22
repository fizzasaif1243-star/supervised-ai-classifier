# Milestone 02: Data Classification Using AI (The Predictive Engine)

## 📌 Project Overview
This project marks the transition from deterministic rule-based control layouts into **Supervised Machine Learning** for the DecodeLabs AI Engineering Track. Instead of hand-coding rules, this pipeline utilizes historical patterns within data to derive mathematical decision boundaries. 

Using the classic **Iris Benchmark Dataset**, this system builds an end-to-end classification pipeline capable of categorizing data across multiple physical dimensions with absolute precision.

---

## 🏗️ Architecture Blueprint (The 3-Part Pipeline)
The engine strictly implements the supervised training framework layout:

1. **Input Phase:** Ingests a balanced 150-sample dataset across 3 unique target classes (Setosa, Versicolor, Virginica) and 4 feature dimensions.
2. **Process Phase:** Shuffles the data structure to eliminate ordering bias, executes an **80/20 train-test split**, and normalizes values using a feature scaling transformer. It then fits a **K-Nearest Neighbors (KNN)** model where $K=5$.
3. **Output Phase:** Applies the optimized map to the testing pool and generates high-fidelity diagnostic scorecards.

---

## ⚡ The Gatekeeper Rule: Feature Scaling
Distance-based learning structures like KNN rely heavily on the spatial proximity of data points. If features have vastly different numeric ranges, the engine becomes heavily biased. 
This pipeline implements `StandardScaler` to transform raw inputs to have a **Mean of 0 and Variance of 1**, ensuring unbiased feature tracking.

---

## 📉 Overcoming the Accuracy Mirage
As detailed in **Artificial intelligence P2.pdf**, relying strictly on overall accuracy can be a dangerous engineering pitfall. To ensure complete transparency, this project implements deeper diagnostic layers:

* **Confusion Matrix:** Tracks True Positives against False Alarms (Type I Errors) and Missed Detections (Type II Errors).
* **Precision & Recall Trade-off:** Separates the reliability of spam-filter style filters (Precision) from highly sensitive medical-style diagnosis thresholds (Recall).
* **F1-Score:** Leverages the harmonic mean to assess the true mathematical structural integrity of the model.

---

## 📊 Performance Matrix Diagnostics
Upon evaluation against the validation test matrix, the engine achieved an overall accuracy of **93%**, displaying excellent performance metrics:

* **Setosa:** Achieved perfect categorization (**1.00 F1-Score**).
* **Versicolor & Virginica:** Properly exposed the expected boundary overlaps in biological datasets. The engine successfully identified the structural trade-offs between precision and recall, proving the system is optimized without overfitting ($K=1$) or underfitting ($K=100$).

---

## 🛠️ Project Specification Checklist
- [x] **Data Loading:** Ingested and mapped the 150-sample balanced Iris dataset.
- [x] **Data Splitting:** Engineered an 80% pattern recognition set and a 20% validation test set.
- [x] **Feature Scaling:** Applied standardization to balance multidimensional numeric biases.
- [x] **Supervised Learning:** Instantiated and fit a robust K-Nearest Neighbors architecture.
- [x] **Output Validation:** Extracted full Confusion Matrix, Precision, Recall, and F1-Score reports.

---

## 🚀 How to Run
Ensure you have `scikit-learn` and `numpy` installed, then launch the predictive script:

```bash
pip install scikit-learn numpy
python classifier.py
