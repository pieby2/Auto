import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

def evaluate_predictions(true_labels, pred_labels, model_name):
    """Prints and returns evaluation metrics."""
    print(f"\n=== Evaluation: {model_name} ===")
    print(classification_report(true_labels, pred_labels))
    
    metrics = {
        'precision': precision_score(true_labels, pred_labels, zero_division=0),
        'recall': recall_score(true_labels, pred_labels, zero_division=0),
        'f1': f1_score(true_labels, pred_labels, zero_division=0)
    }
    return metrics

def plot_anomalies(df, pred_labels, model_name, save_dir="outputs/figures"):
    """Plots the time series and highlights true vs predicted anomalies."""
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(15, 6))
    
    # Plot the original signal
    plt.plot(df['timestamp'], df['value'], label='Temperature', color='blue', alpha=0.5)
    
    # Plot actual true anomalies
    true_anomalies = df[df['is_anomaly'] == 1]
    plt.scatter(true_anomalies['timestamp'], true_anomalies['value'], 
                color='red', label='True Anomaly', s=50, marker='x')
    
    # Plot predicted anomalies
    # Make sure pred_labels length matches df length. 
    # For LSTM, we might have lost a few sequences at the end, so we align by index.
    df_plot = df.copy()
    if len(pred_labels) < len(df_plot):
        df_plot = df_plot.iloc[:len(pred_labels)].copy()
        
    df_plot['pred_anomaly'] = pred_labels
    pred_anomalies = df_plot[df_plot['pred_anomaly'] == 1]
    
    plt.scatter(pred_anomalies['timestamp'], pred_anomalies['value'], 
                color='orange', label='Predicted Anomaly', s=20, alpha=0.7)
    
    plt.title(f'Anomaly Detection: {model_name}')
    plt.xlabel('Time')
    plt.ylabel('Temperature')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"{model_name.lower().replace(' ', '_')}_plot.png")
    plt.savefig(save_path)
    print(f"Saved plot to {save_path}")
    plt.close()
