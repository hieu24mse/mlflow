import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from data_generator import generate_classification_data

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate model and return metrics
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1_score': f1_score(y_test, y_pred, average='weighted')
    }
    
    print(f"\n{model_name} Performance:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    
    return metrics, y_pred

def plot_confusion_matrix(y_test, y_pred, model_name):
    """
    Plot and save confusion matrix
    """
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Save plot
    os.makedirs('plots', exist_ok=True)
    plt.savefig(f'plots/confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plt.close()
    
    return f'plots/confusion_matrix_{model_name.lower().replace(" ", "_")}.png'

def train_simple_models(X_train, X_test, y_train, y_test, experiment_name="Classification_Experiment"):
    """
    Train multiple simple classification models with MLflow tracking
    """
    
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(random_state=42)
    }
    
    results = {}
    
    for model_name, model in models.items():
        with mlflow.start_run(run_name=f"{model_name}_baseline"):
            print(f"\nTraining {model_name}...")
            
            # Train model
            if model_name == 'SVM':
                model.fit(X_train_scaled, y_train)
                metrics, y_pred = evaluate_model(model, X_test_scaled, y_test, model_name)
            else:
                model.fit(X_train, y_train)
                metrics, y_pred = evaluate_model(model, X_test, y_test, model_name)
            
            # Log parameters
            if hasattr(model, 'get_params'):
                for param_name, param_value in model.get_params().items():
                    mlflow.log_param(param_name, param_value)
            
            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log additional info
            mlflow.log_param('data_shape', f"{X_train.shape[0]}x{X_train.shape[1]}")
            mlflow.log_param('model_type', model_name)
            
            # Plot and log confusion matrix
            cm_path = plot_confusion_matrix(y_test, y_pred, model_name)
            mlflow.log_artifact(cm_path)
            
            # Log model
            if model_name == 'SVM':
                # For SVM, we need to save the scaler as well
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    registered_model_name=f"{model_name}_baseline"
                )
                # Save scaler separately
                joblib.dump(scaler, f'scaler_{model_name.lower().replace(" ", "_")}.pkl')
                mlflow.log_artifact(f'scaler_{model_name.lower().replace(" ", "_")}.pkl')
            else:
                mlflow.sklearn.log_model(
                    sk_model=model,
                    artifact_path="model",
                    registered_model_name=f"{model_name}_baseline"
                )
            
            results[model_name] = {
                'model': model,
                'metrics': metrics,
                'run_id': mlflow.active_run().info.run_id
            }
    
    return results

def compare_models(results):
    """
    Compare model performance and identify the best one
    """
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    comparison_df = pd.DataFrame({
        model_name: result['metrics'] 
        for model_name, result in results.items()
    }).T
    
    print(comparison_df)
    
    # Find best model based on F1-score
    best_model_name = comparison_df['f1_score'].idxmax()
    best_f1_score = comparison_df['f1_score'].max()
    
    print(f"\nBest model: {best_model_name} (F1-Score: {best_f1_score:.4f})")
    
    return best_model_name, comparison_df

if __name__ == "__main__":
    # Generate data
    print("Generating classification data...")
    X_train, X_test, y_train, y_test = generate_classification_data(
        n_samples=1000, 
        n_features=20, 
        n_informative=10
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Class distribution: {np.unique(y_train, return_counts=True)}")
    
    # Train models
    results = train_simple_models(X_train, X_test, y_train, y_test)
    
    # Compare models
    best_model_name, comparison_df = compare_models(results)
    
    # Save comparison results
    comparison_df.to_csv('model_comparison.csv')
    print(f"\nModel comparison saved to model_comparison.csv")
    print(f"MLflow UI can be started with: mlflow ui") 