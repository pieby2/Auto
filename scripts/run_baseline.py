import sys
import os

# Add src to Python path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data import load_data, get_train_test_split
from src.baseline_model import train_isolation_forest, predict_anomalies
from src.evaluate import evaluate_predictions, plot_anomalies

def main():
    print("=== Track 3: Baseline Anomaly Detection (Isolation Forest) ===")
    
    # 1. Load Data
    df = load_data()
    train_df, test_df = get_train_test_split(df, train_ratio=0.5)
    
    print(f"Loaded {len(df)} total records.")
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    
    # 2. Train Baseline
    model = train_isolation_forest(train_df)
    
    # 3. Predict on Test Set
    print("Predicting anomalies on test set...")
    pred_labels = predict_anomalies(model, test_df)
    
    # 4. Evaluate
    true_labels = test_df['is_anomaly'].values
    evaluate_predictions(true_labels, pred_labels, model_name="Isolation Forest")
    
    # 5. Plot
    plot_anomalies(test_df, pred_labels, model_name="Isolation_Forest")

if __name__ == "__main__":
    main()
