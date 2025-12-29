"""
Prediction script for hand gesture recognition.

This script performs predictions on new images using trained models.
"""

import argparse
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array


class GesturePredictor:
    """Handle gesture predictions on new images."""
    
    def __init__(self, model_path, img_size=(224, 224)):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the trained model
            img_size: Target image size
        """
        self.model_path = Path(model_path)
        self.img_size = img_size
        
        # Load model
        print(f"📥 Loading model from {self.model_path}...")
        self.model = load_model(self.model_path)
        print("✅ Model loaded successfully!")
        
        # Load class mapping
        with open('data/class_mapping.json', 'r') as f:
            self.class_mapping = json.load(f)
        
        self.class_names = sorted(self.class_mapping.keys())
        self.idx_to_class = {idx: name for name, idx in self.class_mapping.items()}
    
    def preprocess_image(self, image_path):
        """
        Preprocess an image for prediction.
        
        Args:
            image_path: Path to the image
        
        Returns:
            Preprocessed image array
        """
        img = load_img(image_path, target_size=self.img_size)
        img_array = img_to_array(img)
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        
        return img, img_array
    
    def predict(self, image_path, top_k=3):
        """
        Predict gesture for a single image.
        
        Args:
            image_path: Path to the image
            top_k: Number of top predictions to return
        
        Returns:
            Dictionary with prediction results
        """
        # Preprocess image
        img, img_array = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        # Get top-k predictions
        top_indices = np.argsort(predictions[0])[-top_k:][::-1]
        
        results = {
            'image_path': str(image_path),
            'predictions': []
        }
        
        for idx in top_indices:
            results['predictions'].append({
                'gesture': self.class_names[idx],
                'confidence': float(predictions[0][idx])
            })
        
        return results, img
    
    def visualize_prediction(self, image_path, results, save_path=None):
        """
        Visualize prediction results.
        
        Args:
            image_path: Path to the image
            results: Prediction results
            save_path: Optional path to save visualization
        """
        img = load_img(image_path, target_size=self.img_size)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Display image
        ax1.imshow(img, cmap='gray')
        ax1.set_title('Input Image', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Display predictions
        gestures = [p['gesture'] for p in results['predictions']]
        confidences = [p['confidence'] * 100 for p in results['predictions']]
        
        colors = ['green' if i == 0 else 'skyblue' for i in range(len(gestures))]
        bars = ax2.barh(gestures, confidences, color=colors, alpha=0.8)
        
        ax2.set_xlabel('Confidence (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Top Predictions', fontsize=14, fontweight='bold')
        ax2.set_xlim([0, 100])
        
        # Add confidence values on bars
        for bar, conf in zip(bars, confidences):
            width = bar.get_width()
            ax2.text(width + 2, bar.get_y() + bar.get_height()/2,
                    f'{conf:.1f}%', ha='left', va='center', fontweight='bold')
        
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def predict_batch(self, image_dir, output_dir='outputs/predictions'):
        """
        Predict gestures for all images in a directory.
        
        Args:
            image_dir: Directory containing images
            output_dir: Directory to save results
        """
        image_dir = Path(image_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all images
        image_extensions = ['*.png', '*.jpg', '*.jpeg']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(image_dir.glob(ext))
        
        if not image_paths:
            print(f"❌ No images found in {image_dir}")
            return
        
        print(f"\n📊 Processing {len(image_paths)} images...")
        
        all_results = []
        
        for img_path in image_paths:
            results, _ = self.predict(img_path)
            all_results.append(results)
            
            # Save individual visualization
            save_path = output_dir / f'{img_path.stem}_prediction.png'
            self.visualize_prediction(img_path, results, save_path)
            
            # Print results
            top_pred = results['predictions'][0]
            print(f"  {img_path.name}: {top_pred['gesture']} ({top_pred['confidence']*100:.1f}%)")
        
        # Save all results to JSON
        results_path = output_dir / 'batch_predictions.json'
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\n✅ Batch predictions saved to {results_path}")


def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description='Predict hand gestures from images')
    parser.add_argument('--model', type=str, default='advanced',
                       choices=['baseline', 'advanced'],
                       help='Model type to use')
    parser.add_argument('--checkpoint', type=str, default='best',
                       choices=['best', 'final'],
                       help='Which checkpoint to use')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to a single image for prediction')
    parser.add_argument('--batch', type=str, default=None,
                       help='Directory containing images for batch prediction')
    parser.add_argument('--top-k', type=int, default=3,
                       help='Number of top predictions to show')
    
    args = parser.parse_args()
    
    # Determine model path
    model_name = f'{args.model}_model_{args.checkpoint}.keras'
    model_path = Path('models') / model_name
    
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first using: python train.py")
        return
    
    print("\n" + "=" * 60)
    print("Hand Gesture Recognition - Prediction")
    print("=" * 60)
    print(f"Model: {model_path}")
    
    # Create predictor
    predictor = GesturePredictor(model_path)
    
    if args.image:
        # Single image prediction
        print(f"\n🔮 Predicting gesture for: {args.image}")
        
        results, _ = predictor.predict(args.image, top_k=args.top_k)
        
        print("\n" + "=" * 60)
        print("Prediction Results")
        print("=" * 60)
        
        for i, pred in enumerate(results['predictions'], 1):
            print(f"{i}. {pred['gesture']:15s} - {pred['confidence']*100:5.2f}%")
        
        # Visualize
        output_path = Path('outputs') / f'prediction_{Path(args.image).stem}.png'
        output_path.parent.mkdir(exist_ok=True)
        predictor.visualize_prediction(args.image, results, output_path)
        
    elif args.batch:
        # Batch prediction
        print(f"\n🔮 Predicting gestures for images in: {args.batch}")
        predictor.predict_batch(args.batch)
        
    else:
        print("\n❌ Please specify either --image or --batch")
        print("Examples:")
        print("  python predict.py --model advanced --image path/to/image.png")
        print("  python predict.py --model advanced --batch path/to/images/")
    
    print("\n✅ Prediction complete!")


if __name__ == "__main__":
    main()
