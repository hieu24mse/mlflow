import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

class ModelRegistry:
    def __init__(self):
        self.client = MlflowClient()
        
    def get_all_experiments(self):
        """
        Get all experiments from MLflow
        """
        experiments = self.client.search_experiments()
        return experiments
    
    def get_best_model_from_experiment(self, experiment_id, metric="metrics.f1_score"):
        """
        Get the best model from a specific experiment based on a metric
        """
        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            order_by=[f"{metric} DESC"],
            max_results=1
        )
        
        if runs:
            best_run = runs[0]
            return best_run
        return None
    
    def compare_all_models(self):
        """
        Compare all models across all experiments and find the global best
        """
        experiments = self.get_all_experiments()
        all_models = []
        
        print("Comparing models across all experiments...")
        print("="*80)
        
        for experiment in experiments:
            print(f"\nExperiment: {experiment.name}")
            
            # Get all runs from this experiment
            runs = self.client.search_runs(
                experiment_ids=[experiment.experiment_id],
                order_by=["metrics.f1_score DESC"]
            )
            
            for run in runs:
                if run.data.metrics:  # Only consider runs with metrics
                    model_info = {
                        'experiment_name': experiment.name,
                        'run_id': run.info.run_id,
                        'run_name': run.data.tags.get('mlflow.runName', 'Unknown'),
                        'accuracy': run.data.metrics.get('accuracy', 0),
                        'precision': run.data.metrics.get('precision', 0),
                        'recall': run.data.metrics.get('recall', 0),
                        'f1_score': run.data.metrics.get('f1_score', 0),
                        'model_type': run.data.params.get('model_type', 'Unknown'),
                        'tuning_method': run.data.params.get('tuning_method', 'None'),
                        'data_shape': run.data.params.get('data_shape', 'Unknown')
                    }
                    all_models.append(model_info)
        
        # Create DataFrame for comparison
        models_df = pd.DataFrame(all_models)
        
        if not models_df.empty:
            # Sort by F1-score
            models_df = models_df.sort_values('f1_score', ascending=False)
            
            print(f"\nAll Models Comparison (Top 10):")
            print("-" * 120)
            print(models_df.head(10).to_string(index=False))
            
            # Save to CSV
            models_df.to_csv('all_models_comparison.csv', index=False)
            print(f"\nFull comparison saved to 'all_models_comparison.csv'")
            
            return models_df
        else:
            print("No models found with metrics!")
            return pd.DataFrame()
    
    def get_best_global_model(self):
        """
        Find and return the best model globally across all experiments
        """
        models_df = self.compare_all_models()
        
        if not models_df.empty:
            best_model_info = models_df.iloc[0]
            
            print(f"\n{'='*80}")
            print(f"BEST MODEL IDENTIFIED")
            print(f"{'='*80}")
            print(f"Experiment: {best_model_info['experiment_name']}")
            print(f"Run Name: {best_model_info['run_name']}")
            print(f"Run ID: {best_model_info['run_id']}")
            print(f"Model Type: {best_model_info['model_type']}")
            print(f"Tuning Method: {best_model_info['tuning_method']}")
            print(f"Data Shape: {best_model_info['data_shape']}")
            print(f"F1-Score: {best_model_info['f1_score']:.4f}")
            print(f"Accuracy: {best_model_info['accuracy']:.4f}")
            print(f"Precision: {best_model_info['precision']:.4f}")
            print(f"Recall: {best_model_info['recall']:.4f}")
            
            return best_model_info
        else:
            print("No models found!")
            return None
    
    def register_best_model(self, model_name="BestClassificationModel"):
        """
        Register the best model in MLflow Model Registry
        """
        best_model_info = self.get_best_global_model()
        
        if best_model_info is not None:
            run_id = best_model_info['run_id']
            
            try:
                # Register the model
                model_uri = f"runs:/{run_id}/model"
                
                registered_model = mlflow.register_model(
                    model_uri=model_uri,
                    name=model_name
                )
                
                print(f"\n{'='*80}")
                print(f"MODEL REGISTERED SUCCESSFULLY")
                print(f"{'='*80}")
                print(f"Model Name: {model_name}")
                print(f"Version: {registered_model.version}")
                print(f"Source Run ID: {run_id}")
                
                # Add description to the registered model
                description = f"""
                Best performing classification model:
                - Model Type: {best_model_info['model_type']}
                - Tuning Method: {best_model_info['tuning_method']}
                - F1-Score: {best_model_info['f1_score']:.4f}
                - Accuracy: {best_model_info['accuracy']:.4f}
                - Training Data: {best_model_info['data_shape']}
                - Source Experiment: {best_model_info['experiment_name']}
                """
                
                self.client.update_model_version(
                    name=model_name,
                    version=registered_model.version,
                    description=description
                )
                
                # Transition to Production stage
                self.client.transition_model_version_stage(
                    name=model_name,
                    version=registered_model.version,
                    stage="Production",
                    archive_existing_versions=True
                )
                
                print(f"Model transitioned to Production stage!")
                
                return registered_model, best_model_info
                
            except Exception as e:
                print(f"Error registering model: {str(e)}")
                return None, None
        else:
            print("No best model found to register!")
            return None, None
    
    def load_production_model(self, model_name="BestClassificationModel"):
        """
        Load the production model from registry
        """
        try:
            # Get the production version
            production_version = self.client.get_latest_versions(
                name=model_name,
                stages=["Production"]
            )
            
            if production_version:
                model_version = production_version[0]
                model_uri = f"models:/{model_name}/{model_version.version}"
                
                # Load the model
                model = mlflow.sklearn.load_model(model_uri)
                
                print(f"Loaded production model: {model_name} v{model_version.version}")
                return model, model_version
            else:
                print(f"No production model found for {model_name}")
                return None, None
                
        except Exception as e:
            print(f"Error loading production model: {str(e)}")
            return None, None
    
    def get_model_info(self, model_name="BestClassificationModel"):
        """
        Get information about the registered model
        """
        try:
            model = self.client.get_registered_model(model_name)
            print(f"\nModel: {model.name}")
            print(f"Description: {model.description}")
            
            versions = self.client.search_model_versions(f"name='{model_name}'")
            
            print(f"\nModel Versions:")
            for version in versions:
                print(f"  Version {version.version}: {version.current_stage}")
                print(f"    Source: {version.source}")
                print(f"    Description: {version.description}")
                
            return model, versions
            
        except Exception as e:
            print(f"Error getting model info: {str(e)}")
            return None, None

def main():
    """
    Main function to run model registry operations
    """
    registry = ModelRegistry()
    
    print("MLflow Model Registry - Best Model Selection")
    print("="*80)
    
    # Compare all models and register the best one
    registered_model, best_model_info = registry.register_best_model()
    
    if registered_model:
        # Get model information
        print(f"\n{'='*80}")
        print(f"REGISTERED MODEL INFORMATION")
        print(f"{'='*80}")
        registry.get_model_info()
        
        # Test loading the production model
        print(f"\n{'='*80}")
        print(f"TESTING PRODUCTION MODEL LOADING")
        print(f"{'='*80}")
        model, version = registry.load_production_model()
        
        if model:
            print(f"✓ Production model loaded successfully!")
            print(f"Model type: {type(model)}")
            
            # Save model info for Flask app
            model_info = {
                'model_name': 'BestClassificationModel',
                'version': version.version,
                'model_type': best_model_info['model_type'],
                'f1_score': best_model_info['f1_score'],
                'accuracy': best_model_info['accuracy']
            }
            
            # Save to JSON for Flask app
            import json
            with open('production_model_info.json', 'w') as f:
                json.dump(model_info, f, indent=2)
            
            print(f"✓ Model info saved to 'production_model_info.json'")
        else:
            print(f"✗ Failed to load production model!")
    
    else:
        print(f"✗ Failed to register model!")

if __name__ == "__main__":
    main() 