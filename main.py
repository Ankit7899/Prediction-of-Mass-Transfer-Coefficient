import argparse
import logging
import json
import os
from data.dataset import generate_synthetic_kla_data, load_csv_dataset
from model import train_and_evaluate, ModelPaths

def save_sample_csv(df, path="data/sample_synthetic_kla.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logging.info(f"Saved sample data to {path}")

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train model on synthetic data and save")
    parser.add_argument("--data", type=str, default=None, help="Path to CSV dataset to use instead of synthetic")
    parser.add_argument("--test-predict", action="store_true", help="Run a test prediction using saved model")
    args = parser.parse_args()
    paths = ModelPaths()
    if args.train:
        print("Step 1: Loading data...")
        if args.data:
            print(f"Loading dataset from {args.data}")
            df = load_csv_dataset(args.data)
        else:
            print("Generating synthetic dataset...")
            df = generate_synthetic_kla_data(2000)
        print("Step 2: Saving sample data to CSV...")
        save_sample_csv(df, path="data/sample_synthetic_kla.csv")
        print("Step 3: Training model...")
        res = train_and_evaluate(df, save_model=True, model_paths=paths)
        print("Step 4: Model training complete. Results:")
        print(json.dumps(res["results"], indent=2, default=str))
        print(f"Model saved to {paths.model_file}")

        # Plot feature importance (Random Forest only)
        import matplotlib.pyplot as plt
        model = res['best_model']
        if hasattr(model.named_steps['rf'], 'feature_importances_'):
            importances = model.named_steps['rf'].feature_importances_
            features = model.named_steps['pre'].get_feature_names_out()
            plt.figure(figsize=(8,4))
            plt.barh(features, importances)
            plt.xlabel('Importance')
            plt.title('Feature Importance (Random Forest)')
            plt.tight_layout()
            plt.savefig('feature_importance.png')
            plt.show()

        # Plot Actual vs Predicted
        preds = model.predict(df.drop(columns=['kLa']))
        plt.figure(figsize=(6,6))
        plt.scatter(df['kLa'], preds, alpha=0.5)
        plt.xlabel('Actual kLa')
        plt.ylabel('Predicted kLa')
        plt.title('Actual vs Predicted kLa')
        plt.plot([df['kLa'].min(), df['kLa'].max()], [df['kLa'].min(), df['kLa'].max()], 'r--')
        plt.tight_layout()
        plt.savefig('actual_vs_predicted.png')
        plt.show()
    elif args.test_predict:
        import pandas as pd
        print("Step 1: Loading trained model...")
        if not paths.model_file.exists():
            print("Model not found; run with --train first")
            return
        print("Step 2: Loading sample data for prediction...")
        df = pd.read_csv("data/sample_synthetic_kla.csv")
        print("Step 3: Running prediction on first 3 samples...")
        model = train_and_evaluate(df, save_model=False)["best_model"]
        cols = df.columns.drop("kLa")
        sample = df.iloc[:3]
        preds = model.predict(sample[cols])
        print("Step 4: Predictions:")
        print(sample[cols].assign(pred_kLa=preds))
    else:
        print("No action selected. Use --train to create model or --test-predict to run prediction.")

if __name__ == "__main__":
    main()
