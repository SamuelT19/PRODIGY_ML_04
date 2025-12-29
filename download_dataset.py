"""
Download and extract the LeapGestRecog dataset from Kaggle.

This script downloads the hand gesture recognition dataset using the Kaggle API.
If Kaggle credentials are not set up, it provides instructions for manual download.
"""

import sys
from pathlib import Path


def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("❌ Kaggle API credentials not found!")
        print("\nTo set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click 'Create New API Token'")
        print("3. Move the downloaded kaggle.json to ~/.kaggle/")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        print("\nAlternatively, download manually:")
        print("1. Visit: https://www.kaggle.com/gti-upm/leapgestrecog")
        print("2. Click 'Download' button")
        print("3. Extract the zip file to ./leapGestRecog/")
        return False
    
    return True


def download_dataset():
    """Download the dataset using Kaggle API."""
    try:
        import kaggle
        
        print("📥 Downloading LeapGestRecog dataset from Kaggle...")
        print("This may take a while (~2.3 GB)...\n")
        
        # Download dataset
        kaggle.api.dataset_download_files(
            'gti-upm/leapgestrecog',
            path='.',
            unzip=True
        )
        
        print("✅ Dataset downloaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("\nPlease download manually from:")
        print("https://www.kaggle.com/gti-upm/leapgestrecog")
        return False


def verify_dataset():
    """Verify that the dataset was extracted correctly."""
    dataset_path = Path('leapGestRecog')
    
    if not dataset_path.exists():
        print("❌ Dataset directory 'leapGestRecog' not found!")
        return False
    
    # Check for subject directories (00-09)
    subject_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    if len(subject_dirs) < 10:
        print(f"⚠️  Warning: Expected 10 subject directories, found {len(subject_dirs)}")
        return False
    
    print(f"✅ Dataset verified: {len(subject_dirs)} subject directories found")
    
    # Count gesture directories
    gesture_count = 0
    image_count = 0
    
    for subject_dir in subject_dirs:
        gesture_dirs = [d for d in subject_dir.iterdir() if d.is_dir()]
        gesture_count += len(gesture_dirs)
        
        for gesture_dir in gesture_dirs:
            images = list(gesture_dir.glob('*.png'))
            image_count += len(images)
    
    print(f"📊 Total gesture directories: {gesture_count}")
    print(f"📊 Total images: {image_count}")
    
    return True


def main():
    """Main function to download and verify dataset."""
    print("=" * 60)
    print("LeapGestRecog Dataset Download Script")
    print("=" * 60)
    print()
    
    # Check if dataset already exists
    if Path('leapGestRecog').exists():
        print("ℹ️  Dataset directory already exists.")
        response = input("Do you want to re-download? (y/n): ").lower()
        if response != 'y':
            print("Verifying existing dataset...")
            verify_dataset()
            return
    
    # Check Kaggle credentials
    if not check_kaggle_credentials():
        sys.exit(1)
    
    # Download dataset
    if download_dataset():
        print("\nVerifying dataset...")
        verify_dataset()
    else:
        sys.exit(1)
    
    print("\n✅ Dataset setup complete!")
    print("You can now run data_preprocessing.py to prepare the data for training.")


if __name__ == "__main__":
    main()
