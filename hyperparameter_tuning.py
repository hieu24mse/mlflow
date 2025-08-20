import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from data_generator import generate_classification_data
from train_model import evaluate_model, plot_confusion_matrix

def tune_random_forest(X_train, X_test, y_train, y_test, experiment_name="Hyperparameter_Tuning"):
    """
    Hyperparameter tuning for Random Forest using GridSearchCV
    """
    mlflow.set_experiment(experiment_name)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    }
    
    print("Tuning Random Forest hyperparameters...")
    
    with mlflow.start_run(run_name="RandomForest_GridSearch"):
        rf = RandomForestClassifier(random_state=42)
        
        # Perform grid search
        grid_search = GridSearchCV(
            rf, param_grid, cv=5, scoring='f1_weighted', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_rf = grid_search.best_estimator_
        
        # Evaluate
        metrics, y_pred = evaluate_model(best_rf, X_test, y_test, "Random Forest Tuned")
        
        # Log best parameters
        for param_name, param_value in grid_search.best_params_.items():
            mlflow.log_param(f"best_{param_name}", param_value)
        
        # Log metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        mlflow.log_metric("best_cv_score", grid_search.best_score_)
        
        # Log additional info
        mlflow.log_param('tuning_method', 'GridSearchCV')
        mlflow.log_param('cv_folds', 5)
        mlflow.log_param('data_shape', f"{X_train.shape[0]}x{X_train.shape[1]}")
        
        # Plot and log confusion matrix
        cm_path = plot_confusion_matrix(y_test, y_pred, "Random Forest Tuned")
        mlflow.log_artifact(cm_path)
        
        # Log model
        mlflow.sklearn.log_model(
            sk_model=best_rf,
            artifact_path="model",
            registered_model_name="RandomForest_Tuned"
        )
        
        return best_rf, metrics, grid_search.best_params_

def tune_logistic_regression(X_train, X_test, y_train, y_test, experiment_name="Hyperparameter_Tuning"):
    """
    Hyperparameter tuning for Logistic Regression using RandomizedSearchCV
    """
    mlflow.set_experiment(experiment_name)
    
    # Define parameter distribution
    param_dist = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga'],
        'max_iter': [100, 500, 1000, 2000]
    }
    
    print("Tuning Logistic Regression hyperparameters...")
    
    with mlflow.start_run(run_name="LogisticRegression_RandomSearch"):
        lr = LogisticRegression(random_state=42)
        
        # Perform randomized search
        random_search = RandomizedSearchCV(
            lr, param_dist, n_iter=50, cv=5, scoring='f1_weighted',
            random_state=42, n_jobs=-1, verbose=1
        )
        
        random_search.fit(X_train, y_train)
        
        # Get best model
        best_lr = random_search.best_estimator_
        
        # Evaluate
        metrics, y_pred = evaluate_model(best_lr, X_test, y_test, "Logistic Regression Tuned")
        
        # Log best parameters
        for param_name, param_value in random_search.best_params_.items():
            mlflow.log_param(f"best_{param_name}", param_value)
        
        # Log metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        mlflow.log_metric("best_cv_score", random_search.best_score_)
        
        # Log additional info
        mlflow.log_param('tuning_method', 'RandomizedSearchCV')
        mlflow.log_param('cv_folds', 5)
        mlflow.log_param('n_iter', 50)
        mlflow.log_param('data_shape', f"{X_train.shape[0]}x{X_train.shape[1]}")
        
        # Plot and log confusion matrix
        cm_path = plot_confusion_matrix(y_test, y_pred, "Logistic Regression Tuned")
        mlflow.log_artifact(cm_path)
        
        # Log model
        mlflow.sklearn.log_model(
            sk_model=best_lr,
            artifact_path="model",
            registered_model_name="LogisticRegression_Tuned"
        )
        
        return best_lr, metrics, random_search.best_params_

def tune_svm_bayesian(X_train, X_test, y_train, y_test, experiment_name="Hyperparameter_Tuning"):
    """
    Hyperparameter tuning for SVM using Bayesian Optimization (Hyperopt)
    """
    mlflow.set_experiment(experiment_name)
    
    # Scale features for SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define search space
    space = {
        'C': hp.loguniform('C', np.log(0.01), np.log(100)),
        'gamma': hp.loguniform('gamma', np.log(0.001), np.log(1)),
        'kernel': hp.choice('kernel', ['rbf', 'poly', 'sigmoid'])
    }
    
    def objective(params):
        with mlflow.start_run(nested=True):
            svm = SVC(random_state=42, **params)
            
            # Cross-validation score
            cv_scores = cross_val_score(svm, X_train_scaled, y_train, cv=5, scoring='f1_weighted')
            score = cv_scores.mean()
            
            # Log parameters and score
            for param_name, param_value in params.items():
                mlflow.log_param(param_name, param_value)
            mlflow.log_metric('cv_f1_score', score)
            
            # Return negative score (hyperopt minimizes)
            return {'loss': -score, 'status': STATUS_OK}
    
    print("Tuning SVM hyperparameters using Bayesian Optimization...")
    
    with mlflow.start_run(run_name="SVM_BayesianOptimization"):
        trials = Trials()
        
        # Perform Bayesian optimization
        best_params = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=30,
            trials=trials,
            verbose=1
        )
        
        # Convert best params (hyperopt returns indices for categorical)
        if 'kernel' in best_params:
            kernel_choices = ['rbf', 'poly', 'sigmoid']
            best_params['kernel'] = kernel_choices[best_params['kernel']]
        
        # Train final model with best parameters
        best_svm = SVC(random_state=42, **best_params)
        best_svm.fit(X_train_scaled, y_train)
        
        # Evaluate
        metrics, y_pred = evaluate_model(best_svm, X_test_scaled, y_test, "SVM Tuned")
        
        # Log best parameters
        for param_name, param_value in best_params.items():
            mlflow.log_param(f"best_{param_name}", param_value)
        
        # Log metrics
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Log additional info
        mlflow.log_param('tuning_method', 'Bayesian Optimization')
        mlflow.log_param('max_evals', 30)
        mlflow.log_param('data_shape', f"{X_train.shape[0]}x{X_train.shape[1]}")
        
        # Plot and log confusion matrix
        cm_path = plot_confusion_matrix(y_test, y_pred, "SVM Tuned")
        mlflow.log_artifact(cm_path)
        
        # Save and log scaler
        scaler_path = 'scaler_svm_tuned.pkl'
        joblib.dump(scaler, scaler_path)
        mlflow.log_artifact(scaler_path)
        
        # Log model
        mlflow.sklearn.log_model(
            sk_model=best_svm,
            artifact_path="model",
            registered_model_name="SVM_Tuned"
        )
        
        return best_svm, metrics, best_params, scaler

def run_multiple_experiments():
    """
    Run hyperparameter tuning experiments with different data configurations
    """
    data_configs = [
        {"n_samples": 1000, "n_features": 20, "n_informative": 10, "name": "Small"},
        {"n_samples": 1500, "n_features": 25, "n_informative": 15, "name": "Medium"},
        {"n_samples": 2000, "n_features": 30, "n_informative": 20, "name": "Large"}
    ]
    
    all_results = {}
    
    for config in data_configs:
        print(f"\n{'='*60}")
        print(f"Running experiments with {config['name']} dataset")
        print(f"{'='*60}")
        
        # Generate data
        X_train, X_test, y_train, y_test = generate_classification_data(
            n_samples=config['n_samples'],
            n_features=config['n_features'],
            n_informative=config['n_informative']
        )
        
        experiment_name = f"Hyperparameter_Tuning_{config['name']}"
        
        # Tune models
        results = {}
        
        # Random Forest
        rf_model, rf_metrics, rf_params = tune_random_forest(
            X_train, X_test, y_train, y_test, experiment_name
        )
        results['RandomForest'] = {'metrics': rf_metrics, 'params': rf_params}
        
        # Logistic Regression
        lr_model, lr_metrics, lr_params = tune_logistic_regression(
            X_train, X_test, y_train, y_test, experiment_name
        )
        results['LogisticRegression'] = {'metrics': lr_metrics, 'params': lr_params}
        
        # SVM
        svm_model, svm_metrics, svm_params, svm_scaler = tune_svm_bayesian(
            X_train, X_test, y_train, y_test, experiment_name
        )
        results['SVM'] = {'metrics': svm_metrics, 'params': svm_params}
        
        all_results[config['name']] = results
        
        # Save results for this configuration
        config_df = pd.DataFrame({
            model_name: result['metrics'] 
            for model_name, result in results.items()
        }).T
        
        config_df.to_csv(f'tuning_results_{config["name"].lower()}.csv')
        print(f"\nResults saved to tuning_results_{config['name'].lower()}.csv")
        print(config_df)
    
    return all_results

if __name__ == "__main__":
    print("Starting hyperparameter tuning experiments...")
    
    # Run experiments
    all_results = run_multiple_experiments()
    
    # Create overall comparison
    print(f"\n{'='*60}")
    print("OVERALL COMPARISON ACROSS ALL EXPERIMENTS")
    print(f"{'='*60}")
    
    for dataset_name, results in all_results.items():
        print(f"\n{dataset_name} Dataset:")
        comparison_df = pd.DataFrame({
            model_name: result['metrics'] 
            for model_name, result in results.items()
        }).T
        
        best_model = comparison_df['f1_score'].idxmax()
        best_score = comparison_df['f1_score'].max()
        print(f"Best model: {best_model} (F1-Score: {best_score:.4f})")
        print(comparison_df)
    
    print(f"\nMLflow UI can be started with: mlflow ui")
    print("All tuning results have been logged to MLflow!") 