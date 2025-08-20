#!/usr/bin/env python3
"""
MLOps Pipeline Runner
This script runs the complete MLOps pipeline:
1. Generate data
2. Train baseline models
3. Hyperparameter tuning
4. Model comparison and registration
5. Start Flask app (optional)
"""

import subprocess
import sys
import os
import time

def run_command(command, description):
    """
    Run a command and handle errors
    """
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✓ SUCCESS")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("✗ FAILED")
        print("Error:", e.stderr)
        return False

def check_dependencies():
    """
    Check if required dependencies are installed
    """
    print("Checking dependencies...")
    
    required_packages = ['mlflow', 'sklearn', 'pandas', 'numpy', 'flask', 'matplotlib', 'seaborn', 'hyperopt']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - Missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {missing_packages}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    print("✓ All dependencies are installed")
    return True

def main():
    """
    Main pipeline execution
    """
    print("MLOps Classification Pipeline")
    print("="*60)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Step 1: Generate data
    if not run_command(".venv/bin/python3 data_generator.py", "Generate classification datasets"):
        print("Failed to generate data. Exiting...")
        sys.exit(1)
    
    # Step 2: Train baseline models
    if not run_command(".venv/bin/python3 train_model.py", "Train baseline models with MLflow tracking"):
        print("Failed to train baseline models. Exiting...")
        sys.exit(1)
    
    # Step 3: Hyperparameter tuning
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING")
    print("This step will take several minutes...")
    print("="*60)
    
    if not run_command(".venv/bin/python3 hyperparameter_tuning.py", "Hyperparameter tuning experiments"):
        print("Failed to complete hyperparameter tuning. Exiting...")
        sys.exit(1)
    
    # Step 4: Model comparison and registry
    if not run_command(".venv/bin/python3 model_registry.py", "Compare models and register best one"):
        print("Failed to register best model. Exiting...")
        sys.exit(1)
    
    # Step 5: Start MLflow UI in background
    print("\n" + "="*60)
    print("STARTING MLFLOW UI")
    print("="*60)
    print("Starting MLflow UI on http://localhost:5000...")
    print("You can view experiments and models in the web interface.")
    
    # Check if MLflow UI is already running
    try:
        import requests
        response = requests.get("http://localhost:5000", timeout=5)
        print("MLflow UI is already running on port 5000")
    except:
        # Start MLflow UI in background
        subprocess.Popen(["mlflow", "ui", "--port", "5001"], 
                        stdout=subprocess.DEVNULL, 
                        stderr=subprocess.DEVNULL)
        print("MLflow UI started on http://localhost:5001")
    
    # Step 6: Optional - Start Flask app
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Summary:")
    print("✓ Data generation completed")
    print("✓ Baseline models trained")
    print("✓ Hyperparameter tuning completed")
    print("✓ Best model registered in MLflow")
    print("✓ MLflow UI available at http://localhost:5001")
    
    # Ask if user wants to start Flask app
    start_flask = input("\nDo you want to start the Flask web application? (y/n): ").lower().strip()
    
    if start_flask == 'y' or start_flask == 'yes':
        print("\nStarting Flask application...")
        print("The web app will be available at http://localhost:5000")
        print("Press Ctrl+C to stop the application")
        
        try:
            subprocess.run([".venv/bin/python3", "app.py"], check=True)
        except KeyboardInterrupt:
            print("\nFlask application stopped.")
        except subprocess.CalledProcessError as e:
            print(f"Error starting Flask app: {e}")
    else:
        print("\nYou can start the Flask app later by running: python app.py")
    
    print("\n" + "="*60)
    print("USEFUL COMMANDS:")
    print("="*60)
    print("• MLflow UI: mlflow ui --port 5001")
    print("• Flask App: python app.py")
    print("• View results: ls *.csv")
    print("• Check plots: ls plots/")
    print("="*60)

if __name__ == "__main__":
    main() 