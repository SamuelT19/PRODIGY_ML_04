"""
Training script for hand gesture recognition models.

This script handles training of both baseline and advanced models
with proper callbacks and monitoring.
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

from model_baseline import get_baseline_model
from model_advanced import get_transfer_learning_model, unfreeze_base_model, compile_transfer_model


class GestureTrainer:
    """Handle model training for gesture recognition."""
    
    def __init__(self, model_type='baseline', img_size=(224, 224), batch_size=32):
        """
        Initialize the trainer.
        
        Args:
            model_type: 'baseline' or 'advanced'
            img_size: Target image size
            batch_size: Batch size for training
        """
        self.model_type = model_type
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.base_model = None
        self.history = None
        
        # Create directories
        self.models_dir = Path('models')
        self.logs_dir = Path('logs')
        self.models_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
        
        # Load class mapping
        with open('data/class_mapping.json', 'r') as f:
            self.class_mapping = json.load(f)
        self.num_classes = len(self.class_mapping)
        
    def create_data_generators(self):
        """Create data generators for training and validation."""
        print("\n" + "=" * 60)
        print("Creating Data Generators")
        print("=" * 60)
        
        # Load data splits
        train_df = pd.read_csv('data/train.csv')
        val_df = pd.read_csv('data/val.csv')
        
        # Training data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # Validation data (only rescaling)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        train_generator = train_datagen.flow_from_dataframe(
            train_df,
            x_col='image_path',
            y_col='gesture',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True,
            seed=42
        )
        
        val_generator = val_datagen.flow_from_dataframe(
            val_df,
            x_col='image_path',
            y_col='gesture',
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"✅ Training samples: {len(train_df)}")
        print(f"✅ Validation samples: {len(val_df)}")
        print(f"✅ Batch size: {self.batch_size}")
        print(f"✅ Steps per epoch: {len(train_generator)}")
        
        return train_generator, val_generator
    
    def create_callbacks(self, monitor='val_accuracy'):
        """Create training callbacks."""
        model_name = f'{self.model_type}_model'
        
        callbacks = [
            ModelCheckpoint(
                filepath=str(self.models_dir / f'{model_name}_best.keras'),
                monitor=monitor,
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            TensorBoard(
                log_dir=str(self.logs_dir / model_name),
                histogram_freq=1
            )
        ]
        
        return callbacks
    
    def train_baseline(self, epochs=50):
        """Train the baseline CNN model."""
        print("\n" + "=" * 60)
        print("Training Baseline Model")
        print("=" * 60)
        
        # Create model
        self.model = get_baseline_model(
            input_shape=(*self.img_size, 3),
            num_classes=self.num_classes,
            learning_rate=0.001
        )
        
        # Create data generators
        train_gen, val_gen = self.create_data_generators()
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Train model
        print("\n🚀 Starting training...")
        self.history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Save final model
        self.model.save(self.models_dir / f'{self.model_type}_model_final.keras')
        print(f"\n✅ Model saved to {self.models_dir / f'{self.model_type}_model_final.keras'}")
        
        return self.history
    
    def train_advanced(self, epochs=50, fine_tune_epochs=20):
        """Train the advanced transfer learning model."""
        print("\n" + "=" * 60)
        print("Training Advanced Model (Transfer Learning)")
        print("=" * 60)
        
        # Create model
        self.model, self.base_model = get_transfer_learning_model(
            input_shape=(*self.img_size, 3),
            num_classes=self.num_classes,
            learning_rate=0.0001
        )
        
        # Create data generators
        train_gen, val_gen = self.create_data_generators()
        
        # Phase 1: Train with frozen base
        print("\n" + "=" * 60)
        print("Phase 1: Training with frozen base model")
        print("=" * 60)
        
        callbacks = self.create_callbacks()
        
        history1 = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Phase 2: Fine-tuning
        print("\n" + "=" * 60)
        print("Phase 2: Fine-tuning with unfrozen layers")
        print("=" * 60)
        
        # Unfreeze and recompile
        self.model = unfreeze_base_model(self.model, self.base_model, trainable_layers=30)
        self.model = compile_transfer_model(self.model, learning_rate=0.0001, fine_tuning=True)
        
        # Continue training
        history2 = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Combine histories
        self.history = {
            'loss': history1.history['loss'] + history2.history['loss'],
            'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
            'val_loss': history1.history['val_loss'] + history2.history['val_loss'],
            'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy']
        }
        
        # Save final model
        self.model.save(self.models_dir / f'{self.model_type}_model_final.keras')
        print(f"\n✅ Model saved to {self.models_dir / f'{self.model_type}_model_final.keras'}")
        
        return self.history
    
    def save_history(self):
        """Save training history."""
        if self.history is not None:
            history_path = self.models_dir / f'{self.model_type}_history.json'
            
            # Convert numpy types to Python types for JSON serialization
            history_dict = {}
            if isinstance(self.history, dict):
                history_dict = self.history
            else:
                history_dict = self.history.history
            
            serializable_history = {
                key: [float(val) for val in values]
                for key, values in history_dict.items()
            }
            
            with open(history_path, 'w') as f:
                json.dump(serializable_history, f, indent=2)
            
            print(f"✅ Training history saved to {history_path}")
    
    def plot_training_history(self):
        """Plot and save training history."""
        if self.history is None:
            print("⚠️  No training history available")
            return
        
        history_dict = self.history if isinstance(self.history, dict) else self.history.history
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(history_dict['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(history_dict['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2.plot(history_dict['loss'], label='Training Loss', linewidth=2)
        ax2.plot(history_dict['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = Path('outputs') / f'{self.model_type}_training_history.png'
        output_path.parent.mkdir(exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Training history plot saved to {output_path}")
        plt.close()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train hand gesture recognition model')
    parser.add_argument('--model', type=str, default='baseline', 
                       choices=['baseline', 'advanced'],
                       help='Model type to train')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs for initial training')
    parser.add_argument('--fine-tune-epochs', type=int, default=20,
                       help='Number of epochs for fine-tuning (advanced model only)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("Hand Gesture Recognition - Model Training")
    print("=" * 60)
    print(f"Model type: {args.model}")
    print(f"Epochs: {args.epochs}")
    if args.model == 'advanced':
        print(f"Fine-tune epochs: {args.fine_tune_epochs}")
    print(f"Batch size: {args.batch_size}")
    
    # Create trainer
    trainer = GestureTrainer(
        model_type=args.model,
        batch_size=args.batch_size
    )
    
    # Train model
    if args.model == 'baseline':
        trainer.train_baseline(epochs=args.epochs)
    else:
        trainer.train_advanced(epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs)
    
    # Save history and plots
    trainer.save_history()
    trainer.plot_training_history()
    
    print("\n" + "=" * 60)
    print("✅ Training Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print(f"1. Review training plots in outputs/{args.model}_training_history.png")
    print(f"2. Evaluate model with: python evaluate.py --model {args.model}")


if __name__ == "__main__":
    main()
