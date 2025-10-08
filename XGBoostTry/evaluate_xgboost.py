import numpy as np
import pandas as pd
from model_xgboost import XGBoostModel
from utils import load_client_data
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

GLOBAL_MODEL_PATH = "global_xgboost_model.ubj"
CSV_PATH = "data/partition_4.csv"

def plot_feature_importance(model, feature_names=None, top_n=20):
    """Plot feature importance."""
    importance_dict = model.get_feature_importance(importance_type='gain')
    
    if not importance_dict:
        print("⚠️ No feature importance available")
        return
    
    # Sort by importance
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    # Take top N
    top_features = sorted_importance[:top_n]
    
    features = [f[0] for f in top_features]
    importances = [f[1] for f in top_features]
    
    # Create plot
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(features)), importances, color='skyblue')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Gain', fontsize=12)
    plt.title(f'Top {len(features)} Feature Importances (by Gain)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('xgboost_feature_importance.png', dpi=300, bbox_inches='tight')
    print("✅ Feature importance plot saved to xgboost_feature_importance.png")
    plt.show()

def plot_confusion_matrix(cm, title="Confusion Matrix"):
    """Plot confusion matrix."""
    plt.figure(figsize=(8, 6))
    
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.colorbar()
    
    classes = ['Benign', 'Malicious']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=16, fontweight='bold')
    
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('xgboost_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix saved to xgboost_confusion_matrix.png")
    plt.show()

if __name__ == "__main__":
    print("="*70)
    print("🎯 XGBOOST GLOBAL MODEL EVALUATION")
    print("="*70)
    
    # Load data
    print(f"\n📂 Loading data from {CSV_PATH}...")
    train_ds, test_ds, in_dim = load_client_data(CSV_PATH)
    
    # Convert to numpy
    X_test = np.array([test_ds[i][0].numpy() for i in range(len(test_ds))])
    y_test = np.array([test_ds[i][1].numpy() for i in range(len(test_ds))])
    
    print(f"✅ Loaded {len(X_test)} test samples")
    print(f"   Features: {X_test.shape[1]}")
    print(f"   Class distribution: Benign={np.sum(y_test==0)}, Malicious={np.sum(y_test==1)}")
    
    # Load model
    print(f"\n📥 Loading model from {GLOBAL_MODEL_PATH}...")
    model = XGBoostModel()
    try:
        model.load(GLOBAL_MODEL_PATH)
    except FileNotFoundError:
        print(f"❌ Error: Model file not found at {GLOBAL_MODEL_PATH}")
        print("Make sure you have run sim_xgboost.py first!")
        exit(1)
    
    # Evaluate with default threshold (0.5)
    print("\n" + "="*70)
    print("📊 EVALUATION RESULTS (Threshold = 0.5)")
    print("="*70)
    
    metrics = model.evaluate(X_test, y_test, threshold=0.5)
    probs = model.predict_proba(X_test)
    preds = model.predict(X_test, threshold=0.5)
    
    for metric, value in metrics.items():
        print(f"{metric.capitalize():12s}: {value:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    print("\n📊 Confusion Matrix:")
    print("                Predicted")
    print("              Benign  Malicious")
    print(f"Actual Benign    {cm[0,0]:4d}    {cm[0,1]:4d}")
    print(f"     Malicious   {cm[1,0]:4d}    {cm[1,1]:4d}")
    
    # Detailed classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, preds, target_names=['Benign', 'Malicious'], digits=4))
    
    # Find optimal threshold for better recall
    print("\n" + "="*70)
    print("🎯 THRESHOLD OPTIMIZATION")
    print("="*70)
    
    from sklearn.metrics import precision_recall_curve
    
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    thresholds = np.append(thresholds, 1.0)
    
    # Find threshold for 80% recall
    recall_80_idx = np.where(recalls >= 0.80)[0]
    if len(recall_80_idx) > 0:
        idx = recall_80_idx[0]
        optimal_threshold = thresholds[idx]
        
        print(f"\n🎯 Optimal Threshold for 80% Recall: {optimal_threshold:.4f}")
        print(f"   Precision: {precisions[idx]:.4f}")
        print(f"   Recall:    {recalls[idx]:.4f}")
        
        # Re-evaluate with optimal threshold
        preds_optimal = model.predict(X_test, threshold=optimal_threshold)
        metrics_optimal = model.evaluate(X_test, y_test, threshold=optimal_threshold)
        
        print("\n📊 Metrics at Optimal Threshold:")
        for metric, value in metrics_optimal.items():
            print(f"{metric.capitalize():12s}: {value:.4f}")
    else:
        print("⚠️ Could not find threshold for 80% recall")
    
    # Find threshold for max F1
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    max_f1_idx = np.argmax(f1_scores)
    max_f1_threshold = thresholds[max_f1_idx]
    
    print(f"\n🎯 Optimal Threshold for Max F1: {max_f1_threshold:.4f}")
    print(f"   Precision: {precisions[max_f1_idx]:.4f}")
    print(f"   Recall:    {recalls[max_f1_idx]:.4f}")
    print(f"   F1 Score:  {f1_scores[max_f1_idx]:.4f}")
    
    # Save results
    results = {
        'threshold_0.5': metrics,
        'optimal_recall_80': metrics_optimal if len(recall_80_idx) > 0 else None,
        'optimal_threshold_recall_80': optimal_threshold if len(recall_80_idx) > 0 else None,
        'max_f1_threshold': max_f1_threshold,
    }
    
    results_df = pd.DataFrame([{
        'model': 'XGBoost',
        'threshold': 0.5,
        **metrics
    }])
    
    if len(recall_80_idx) > 0:
        results_df = pd.concat([results_df, pd.DataFrame([{
            'model': 'XGBoost',
            'threshold': optimal_threshold,
            **metrics_optimal
        }])], ignore_index=True)
    
    results_df.to_csv('xgboost_evaluation_results.csv', index=False)
    print("\n✅ Results saved to xgboost_evaluation_results.csv")
    
    # Plot confusion matrix
    print("\n📊 Generating visualizations...")
    plot_confusion_matrix(cm, title="XGBoost Confusion Matrix (Threshold=0.5)")
    
    # Plot feature importance
    plot_feature_importance(model)
    
    print("\n" + "="*70)
    print("✅ EVALUATION COMPLETE")
    print("="*70)