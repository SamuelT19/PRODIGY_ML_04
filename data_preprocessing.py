"""
Data preprocessing and exploration for LeapGestRecog dataset.

This script:
1. Explores the dataset structure
2. Analyzes image dimensions and distributions
3. Creates train/validation/test splits
4. Implements data augmentation
5. Creates data generators for training
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import load_img, img_to_array
import json


class DatasetPreprocessor:
    """Handle dataset preprocessing and preparation."""
    
    def __init__(self, dataset_path='leapGestRecog', img_size=(224, 224)):
        """
        Initialize the preprocessor.
        
        Args:
            dataset_path: Path to the dataset directory
            img_size: Target image size (height, width)
        """
        self.dataset_path = Path(dataset_path)
        self.img_size = img_size
        self.gesture_classes = []
        self.data_info = []
        
    def explore_dataset(self):
        """Explore and analyze the dataset structure."""
        print("=" * 60)
        print("Dataset Exploration")
        print("=" * 60)
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")
        
        # Get all subject directories
        subject_dirs = sorted([d for d in self.dataset_path.iterdir() if d.is_dir()])
        print(f"\n📁 Number of subjects: {len(subject_dirs)}")
        
        # Collect gesture information
        gesture_counts = {}
        
        for subject_dir in subject_dirs:
            subject_id = subject_dir.name
            gesture_dirs = sorted([d for d in subject_dir.iterdir() if d.is_dir()])
            
            for gesture_dir in gesture_dirs:
                gesture_name = gesture_dir.name
                
                # Extract gesture label (remove number prefix)
                gesture_label = '_'.join(gesture_name.split('_')[1:])
                
                if gesture_label not in self.gesture_classes:
                    self.gesture_classes.append(gesture_label)
                
                # Count images
                images = list(gesture_dir.glob('*.png'))
                
                for img_path in images:
                    self.data_info.append({
                        'subject_id': subject_id,
                        'gesture': gesture_label,
                        'image_path': str(img_path)
                    })
                
                if gesture_label not in gesture_counts:
                    gesture_counts[gesture_label] = 0
                gesture_counts[gesture_label] += len(images)
        
        self.gesture_classes = sorted(self.gesture_classes)
        
        print(f"🤚 Number of gesture classes: {len(self.gesture_classes)}")
        print(f"📊 Gesture classes: {self.gesture_classes}")
        print(f"🖼️  Total images: {len(self.data_info)}")
        
        # Display gesture distribution
        print("\n" + "=" * 60)
        print("Gesture Distribution")
        print("=" * 60)
        for gesture, count in sorted(gesture_counts.items()):
            print(f"{gesture:15s}: {count:5d} images")
        
        return pd.DataFrame(self.data_info)
    
    def visualize_samples(self, df, output_dir='outputs'):
        """Visualize sample images from each gesture class."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "=" * 60)
        print("Visualizing Sample Images")
        print("=" * 60)
        
        n_classes = len(self.gesture_classes)
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        for idx, gesture in enumerate(self.gesture_classes):
            # Get a random sample for this gesture
            gesture_samples = df[df['gesture'] == gesture]
            if len(gesture_samples) > 0:
                sample_path = gesture_samples.iloc[0]['image_path']
                img = load_img(sample_path, target_size=self.img_size)
                
                axes[idx].imshow(img, cmap='gray')
                axes[idx].set_title(f'{gesture}\n({len(gesture_samples)} images)', 
                                   fontsize=10, fontweight='bold')
                axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path / 'gesture_samples.png', dpi=150, bbox_inches='tight')
        print(f"✅ Sample visualization saved to {output_path / 'gesture_samples.png'}")
        plt.close()
        
        # Plot distribution
        gesture_counts = df['gesture'].value_counts()
        plt.figure(figsize=(12, 6))
        sns.barplot(x=gesture_counts.index, y=gesture_counts.values, palette='viridis')
        plt.xlabel('Gesture Class', fontsize=12, fontweight='bold')
        plt.ylabel('Number of Images', fontsize=12, fontweight='bold')
        plt.title('Distribution of Images Across Gesture Classes', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(output_path / 'gesture_distribution.png', dpi=150, bbox_inches='tight')
        print(f"✅ Distribution plot saved to {output_path / 'gesture_distribution.png'}")
        plt.close()
    
    def create_splits(self, df, test_size=0.15, val_size=0.15, random_state=42):
        """
        Create train/validation/test splits.
        
        Args:
            df: DataFrame with image information
            test_size: Proportion of data for testing
            val_size: Proportion of training data for validation
            random_state: Random seed for reproducibility
        """
        print("\n" + "=" * 60)
        print("Creating Data Splits")
        print("=" * 60)
        
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            stratify=df['gesture'],
            random_state=random_state
        )
        
        # Second split: separate validation from training
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size / (1 - test_size),  # Adjust for already removed test set
            stratify=train_val_df['gesture'],
            random_state=random_state
        )
        
        print(f"📊 Training samples:   {len(train_df):5d} ({len(train_df)/len(df)*100:.1f}%)")
        print(f"📊 Validation samples: {len(val_df):5d} ({len(val_df)/len(df)*100:.1f}%)")
        print(f"📊 Test samples:       {len(test_df):5d} ({len(test_df)/len(df)*100:.1f}%)")
        
        # Save splits
        output_dir = Path('data')
        output_dir.mkdir(exist_ok=True)
        
        train_df.to_csv(output_dir / 'train.csv', index=False)
        val_df.to_csv(output_dir / 'val.csv', index=False)
        test_df.to_csv(output_dir / 'test.csv', index=False)
        
        print(f"\n✅ Splits saved to {output_dir}/")
        
        # Save gesture classes mapping
        class_mapping = {gesture: idx for idx, gesture in enumerate(self.gesture_classes)}
        with open(output_dir / 'class_mapping.json', 'w') as f:
            json.dump(class_mapping, f, indent=2)
        
        print(f"✅ Class mapping saved to {output_dir / 'class_mapping.json'}")
        
        return train_df, val_df, test_df
    
    def create_data_generators(self, batch_size=32):
        """
        Create data generators with augmentation for training.
        
        Args:
            batch_size: Batch size for training
        """
        print("\n" + "=" * 60)
        print("Creating Data Generators")
        print("=" * 60)
        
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
        
        # Validation and test data (only rescaling)
        val_test_datagen = ImageDataGenerator(rescale=1./255)
        
        print("✅ Data augmentation configured:")
        print("   - Rotation: ±15°")
        print("   - Shifts: ±10%")
        print("   - Zoom: ±10%")
        print("   - Horizontal flip: Yes")
        print("   - Brightness: 0.8-1.2")
        
        return train_datagen, val_test_datagen
    
    def visualize_augmentation(self, df, output_dir='outputs'):
        """Visualize the effect of data augmentation."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "=" * 60)
        print("Visualizing Data Augmentation")
        print("=" * 60)
        
        # Get a sample image
        sample_path = df.iloc[0]['image_path']
        img = load_img(sample_path, target_size=self.img_size)
        img_array = img_to_array(img)
        img_array = img_array.reshape((1,) + img_array.shape)
        
        # Create augmentation generator
        datagen = ImageDataGenerator(
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # Generate augmented samples
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        # Original image
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Augmented images
        i = 1
        for batch in datagen.flow(img_array, batch_size=1):
            axes[i].imshow(batch[0].astype('uint8'), cmap='gray')
            axes[i].set_title(f'Augmented {i}', fontsize=12, fontweight='bold')
            axes[i].axis('off')
            i += 1
            if i >= 8:
                break
        
        plt.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(output_path / 'augmentation_examples.png', dpi=150, bbox_inches='tight')
        print(f"✅ Augmentation examples saved to {output_path / 'augmentation_examples.png'}")
        plt.close()


def main():
    """Main function to run preprocessing pipeline."""
    print("\n" + "=" * 60)
    print("LeapGestRecog Data Preprocessing")
    print("=" * 60)
    
    # Initialize preprocessor
    preprocessor = DatasetPreprocessor()
    
    # Explore dataset
    df = preprocessor.explore_dataset()
    
    # Visualize samples
    preprocessor.visualize_samples(df)
    
    # Create splits
    train_df, val_df, test_df = preprocessor.create_splits(df)
    
    # Create data generators
    train_datagen, val_test_datagen = preprocessor.create_data_generators()
    
    # Visualize augmentation
    preprocessor.visualize_augmentation(train_df)
    
    print("\n" + "=" * 60)
    print("✅ Preprocessing Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Review the visualizations in the 'outputs/' directory")
    print("2. Check the data splits in the 'data/' directory")
    print("3. Run model training with: python train.py")


if __name__ == "__main__":
    main()
