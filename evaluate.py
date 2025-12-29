"""
Evaluation script for hand gesture recognition models.

This script evaluates trained models on the test set and generates
comprehensive metrics and visualizations.
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class ModelEvaluator:
    """Handle model evaluation and visualization."""
    
    def __init__(self, model_path, img_size=(224, 224), batch_size=32):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to the trained model
            img_size: Target image size
            batch_size: Batch size for evaluation
        """
        self.model_path = Path(model_path)
        self.img_size = img_size
        self.batch_size = batch_size
        
        # Load model
        print(f"📥 Loading model from {self.model_path}...")
        self.model = load_model(self.model_path)
        print("✅ Model loaded successfully!")
        
        # Load class mapping
        with open('data/class_mapping.json', 'r') as f:
            self.class_mapping = json.load(f)
        
        self.class_names = sorted(self.class_mapping.keys())
        
        # Create output directory
        self.output_dir = Path('outputs')
        self.output_dir.mkdir(exist_ok=True)
    
    def create_test_generator(self):
        """Create data generator for test set."""
        test_df = pd.read_csv('data/test.csv')
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        test_generator = test_datagen.flow_from_dataframe(
            test_df,
            x_col='image_path',
            y_col='gesture',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return test_generator, test_df
    
    def evaluate(self):
        """Evaluate model on test set."""
        print("\n" + "=" * 60)
        print("Evaluating Model on Test Set")
        print("=" * 60)
        
        # Create test generator
        test_gen, test_df = self.create_test_generator()
        
        # Evaluate
        print("\n🔍 Running evaluation...")
        results = self.model.evaluate(test_gen, verbose=1)
        
        print("\n" + "=" * 60)
        print("Test Results")
        print("=" * 60)
        print(f"Test Loss: {results[0]:.4f}")
        print(f"Test Accuracy: {results[1]:.4f} ({results[1]*100:.2f}%)")
        
        # Get predictions
        print("\n🔮 Generating predictions...")
        predictions = self.model.predict(test_gen, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        y_true = test_gen.classes
        
        return y_true, y_pred, predictions
    
    def generate_classification_report(self, y_true, y_pred):
        """Generate and save classification report."""
        print("\n" + "=" * 60)
        print("Classification Report")
        print("=" * 60)
        
        report = classification_report(
            y_true, 
            y_pred, 
            target_names=self.class_names,
            digits=4
        )
        
        print(report)
        
        # Save report
        report_path = self.output_dir / f'{self.model_path.stem}_classification_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\n✅ Classification report saved to {report_path}")
        
        # Generate per-class accuracy
        report_dict = classification_report(
            y_true, 
            y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        return report_dict
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot and save confusion matrix."""
        print("\n📊 Generating confusion matrix...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Plot counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names,
                   ax=ax1, cbar_kws={'label': 'Count'})
        ax1.set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted Label', fontsize=12)
        ax1.set_ylabel('True Label', fontsize=12)
        
        # Plot percentages
        sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   ax=ax2, cbar_kws={'label': 'Percentage (%)'})
        ax2.set_title('Confusion Matrix (Percentages)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Predicted Label', fontsize=12)
        ax2.set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        
        output_path = self.output_dir / f'{self.model_path.stem}_confusion_matrix.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to {output_path}")
        plt.close()
    
    def plot_per_class_accuracy(self, report_dict):
        """Plot per-class accuracy."""
        print("\n📊 Generating per-class accuracy plot...")
        
        # Extract per-class metrics
        classes = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for class_name in self.class_names:
            if class_name in report_dict:
                classes.append(class_name)
                precisions.append(report_dict[class_name]['precision'])
                recalls.append(report_dict[class_name]['recall'])
                f1_scores.append(report_dict[class_name]['f1-score'])
        
        # Create plot
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.bar(x - width, precisions, width, label='Precision', alpha=0.8)
        ax.bar(x, recalls, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Gesture Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        output_path = self.output_dir / f'{self.model_path.stem}_per_class_metrics.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Per-class metrics plot saved to {output_path}")
        plt.close()
    
    def visualize_predictions(self, predictions, n_samples=10):
        """Visualize sample predictions."""
        print("\n📊 Generating prediction samples...")
        
        test_df = pd.read_csv('data/test.csv')
        
        # Select random samples
        np.random.seed(42)
        indices = np.random.choice(len(test_df), min(n_samples, len(test_df)), replace=False)
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        from tensorflow.keras.utils import load_img, img_to_array
        
        for idx, sample_idx in enumerate(indices):
            if idx >= 10:
                break
            
            # Load image
            img_path = test_df.iloc[sample_idx]['image_path']
            true_label = test_df.iloc[sample_idx]['gesture']
            
            img = load_img(img_path, target_size=self.img_size)
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Get prediction
            pred = self.model.predict(img_array, verbose=0)
            pred_class_idx = np.argmax(pred[0])
            pred_label = self.class_names[pred_class_idx]
            confidence = pred[0][pred_class_idx] * 100
            
            # Plot
            axes[idx].imshow(img, cmap='gray')
            
            color = 'green' if pred_label == true_label else 'red'
            title = f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%'
            axes[idx].set_title(title, fontsize=9, color=color, fontweight='bold')
            axes[idx].axis('off')
        
        plt.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', 
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        output_path = self.output_dir / f'{self.model_path.stem}_sample_predictions.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Sample predictions saved to {output_path}")
        plt.close()
    
    def save_results(self, y_true, y_pred, predictions):
        """Save evaluation results to JSON."""
        accuracy = accuracy_score(y_true, y_pred)
        
        results = {
            'model_path': str(self.model_path),
            'test_accuracy': float(accuracy),
            'num_test_samples': len(y_true),
            'num_classes': len(self.class_names),
            'class_names': self.class_names
        }
        
        results_path = self.output_dir / f'{self.model_path.stem}_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to {results_path}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate hand gesture recognition model')
    parser.add_argument('--model', type=str, default='advanced',
                       choices=['baseline', 'advanced'],
                       help='Model type to evaluate')
    parser.add_argument('--checkpoint', type=str, default='best',
                       choices=['best', 'final'],
                       help='Which checkpoint to evaluate')
    
    args = parser.parse_args()
    
    # Determine model path
    model_name = f'{args.model}_model_{args.checkpoint}.keras'
    model_path = Path('models') / model_name
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first using: python train.py")
        return
    
    print("\n" + "=" * 60)
    print("Hand Gesture Recognition - Model Evaluation")
    print("=" * 60)
    print(f"Model: {model_path}")
    
    # Create evaluator
    evaluator = ModelEvaluator(model_path)
    
    # Evaluate
    y_true, y_pred, predictions = evaluator.evaluate()
    
    # Generate reports and visualizations
    report_dict = evaluator.generate_classification_report(y_true, y_pred)
    evaluator.plot_confusion_matrix(y_true, y_pred)
    evaluator.plot_per_class_accuracy(report_dict)
    evaluator.visualize_predictions(predictions)
    evaluator.save_results(y_true, y_pred, predictions)
    
    print("\n" + "=" * 60)
    print("✅ Evaluation Complete!")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - Confusion matrix: outputs/{model_path.stem}_confusion_matrix.png")
    print(f"  - Per-class metrics: outputs/{model_path.stem}_per_class_metrics.png")
    print(f"  - Sample predictions: outputs/{model_path.stem}_sample_predictions.png")
    print(f"  - Classification report: outputs/{model_path.stem}_classification_report.txt")
    print(f"  - Results JSON: outputs/{model_path.stem}_results.json")


if __name__ == "__main__":
    main()
