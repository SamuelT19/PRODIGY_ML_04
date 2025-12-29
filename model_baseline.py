"""
Baseline CNN model for hand gesture recognition.

This module implements a simple convolutional neural network
for classifying hand gestures.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def create_baseline_model(input_shape=(224, 224, 3), num_classes=10):
    """
    Create a baseline CNN model for gesture recognition.
    
    Architecture:
    - 3 Convolutional blocks (Conv2D + BatchNorm + MaxPool + Dropout)
    - Fully connected layers with dropout
    - Softmax output layer
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of gesture classes
    
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        # First convolutional block
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Second convolutional block
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Third convolutional block
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Flatten and fully connected layers
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    return model


def compile_baseline_model(model, learning_rate=0.001):
    """
    Compile the baseline model with optimizer and loss function.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
    
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_baseline_model(input_shape=(224, 224, 3), num_classes=10, learning_rate=0.001):
    """
    Create and compile the baseline model.
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of gesture classes
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled Keras model
    """
    model = create_baseline_model(input_shape, num_classes)
    model = compile_baseline_model(model, learning_rate)
    
    print("=" * 60)
    print("Baseline CNN Model")
    print("=" * 60)
    model.summary()
    print("=" * 60)
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = get_baseline_model()
    print("\n✅ Baseline model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
