"""
Advanced model using transfer learning for hand gesture recognition.

This module implements a transfer learning approach using MobileNetV2
pre-trained on ImageNet.
"""

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam


def create_transfer_learning_model(input_shape=(224, 224, 3), num_classes=10, trainable_layers=30):
    """
    Create a transfer learning model using MobileNetV2.
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of gesture classes
        trainable_layers: Number of top layers to make trainable for fine-tuning
    
    Returns:
        Keras model
    """
    # Load pre-trained MobileNetV2 (without top classification layer)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the complete model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model, base_model


def unfreeze_base_model(model, base_model, trainable_layers=30):
    """
    Unfreeze the top layers of the base model for fine-tuning.
    
    Args:
        model: Complete model
        base_model: Base MobileNetV2 model
        trainable_layers: Number of top layers to unfreeze
    
    Returns:
        Model with unfrozen layers
    """
    # Unfreeze the base model
    base_model.trainable = True
    
    # Freeze all layers except the last trainable_layers
    for layer in base_model.layers[:-trainable_layers]:
        layer.trainable = False
    
    print(f"✅ Unfroze top {trainable_layers} layers for fine-tuning")
    
    return model


def compile_transfer_model(model, learning_rate=0.0001, fine_tuning=False):
    """
    Compile the transfer learning model.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for optimizer
        fine_tuning: Whether this is for fine-tuning (uses lower learning rate)
    
    Returns:
        Compiled model
    """
    if fine_tuning:
        learning_rate = learning_rate / 10  # Use lower learning rate for fine-tuning
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_transfer_learning_model(input_shape=(224, 224, 3), num_classes=10, 
                                learning_rate=0.0001, trainable_layers=30):
    """
    Create and compile the transfer learning model.
    
    Args:
        input_shape: Shape of input images
        num_classes: Number of gesture classes
        learning_rate: Learning rate for optimizer
        trainable_layers: Number of layers to make trainable
    
    Returns:
        Tuple of (compiled model, base model)
    """
    model, base_model = create_transfer_learning_model(input_shape, num_classes, trainable_layers)
    model = compile_transfer_model(model, learning_rate)
    
    print("=" * 60)
    print("Transfer Learning Model (MobileNetV2)")
    print("=" * 60)
    model.summary()
    print("=" * 60)
    
    # Count trainable vs non-trainable parameters
    trainable_params = sum([layer.count_params() for layer in model.layers if layer.trainable])
    non_trainable_params = sum([layer.count_params() for layer in model.layers if not layer.trainable])
    
    print(f"\nTrainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable_params:,}")
    print(f"Total parameters: {trainable_params + non_trainable_params:,}")
    
    return model, base_model


if __name__ == "__main__":
    # Test model creation
    model, base_model = get_transfer_learning_model()
    print("\n✅ Transfer learning model created successfully!")
