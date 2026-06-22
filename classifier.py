import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

def main():
    print("--- DecodeLabs Predictive Engine Initialized ---")
    print("Phase: Supervised Learning (K-Nearest Neighbors)\n")

    # 1. INPUT PHASE: Load and Explore the Data Benchmark
    iris = load_iris()
    X = iris.data  # Features: Sepal/Petal dimensions
    y = iris.target  # Target classes (Setosa, Versicolor, Virginica)
    
    print(f"[INFO] Dataset Loaded Successfully.")
    print(f"[INFO] Samples: {X.shape[0]} | Dimensions: {X.shape[1]} | Classes: {len(iris.target_names)}")
    print(f"[INFO] Feature Dimensions: {iris.feature_names}\n")

    # 2. THE GATEKEEPER RULE: Feature Scaling (Standardization)
    # Scales variables so variance does not bias distance algorithms
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("[INFO] Feature scaling complete (Mean = 0, Variance = 1).\n")

    # 3. STRUCTURAL INTEGRITY: Train-Test Split (80% Training, 20% Testing)
    # stratify=y ensures a balanced class selection across both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[INFO] Structural Split Executed.")
    print(f"       -> Training Set Matrix: {X_train.shape}")
    print(f"       -> Testing Validation Set Matrix: {X_test.shape}\n")

    # 4. PROCESS PHASE: Instantiate and Fit KNN Engine
    k_value = 5
    model = KNeighborsClassifier(n_neighbors=k_value)
    
    print(f"[MODEL] Training KNN Classification Engine (K = {k_value})...")
    model.fit(X_train, y_train)
    print("[MODEL] Optimization complete. Map boundaries memorized.\n")

    # 5. OUTPUT VALIDATION PHASE: Apply Logic & Generate Evaluation Metrics
    print("[EVAL] Generating predictions on validation test set...")
    predictions = model.predict(X_test)
    
    # Generate Confusion Matrix data points
    cm = confusion_matrix(y_test, predictions)
    
    print("\n================ DIAGNOSTIC REPORT ================")
    print("\n--- Confusion Matrix ---")
    print(cm)
    print("\n* Legend Layout:")
    print(" [ [ True Setosa,   False Versi,    False Virgin ]")
    print("   [ False Setosa,  True Versi,     False Virgin ]")
    print("   [ False Setosa,  False Versi,    True Virgin  ] ]")
    
    print("\n--- Core Matrix Evaluations ---")
    # Generates exact Precision, Recall, and F1-Score breakdown metrics
    print(classification_report(y_test, predictions, target_names=iris.target_names))
    print("===================================================\n")

if __name__ == "__main__":
    main()