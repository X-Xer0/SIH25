"""TensorFlow model definitions for teacher and student models."""
import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Tuple, Optional

def create_student_model(input_dim: int = 6) -> Model:
    """
    Create small MLP student model for on-device inference.
    Target: <200KB quantized, <1MB unquantized.
    """
    model = tf.keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_dim,),
                    kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        layers.Dropout(0.1),
        layers.Dense(32, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        layers.Dense(8, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    return model

def create_teacher_model(input_dim: int = 6, embedding_dim: int = 50) -> Model:
    """
    Create larger teacher model with embedding capabilities.
    Used for distillation to student model.
    """
    # Numeric features
    numeric_input = layers.Input(shape=(input_dim,), name='numeric_features')
    
    # Embedding layers for categorical features (optional)
    skill_input = layers.Input(shape=(1,), name='skill_similarity')
    edu_input = layers.Input(shape=(1,), name='education_match')
    
    # Process through wider network
    x = layers.Concatenate()([numeric_input, skill_input, edu_input])
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation='relu')(x)
    x = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(
        inputs=[numeric_input, skill_input, edu_input],
        outputs=x
    )
    
    return model

def compile_model(model: Model, learning_rate: float = 0.001) -> Model:
    """Compile model with appropriate optimizer and metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
            tf.keras.metrics.AUC(name='auc')
        ]
    )
    return model

def calculate_model_size(model: Model) -> Tuple[float, float]:
    """Calculate model size in MB for saved model and potential TFLite."""
    # Save model temporarily to calculate size
    model.save('/tmp/model_size_check')
    
    import os
    total_size = 0
    for dirpath, dirnames, filenames in os.walk('/tmp/model_size_check'):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    
    saved_model_size = total_size / (1024 * 1024)  # MB
    
    # Estimate TFLite size (typically 60-80% of SavedModel)
    estimated_tflite_size = saved_model_size * 0.7
    
    return saved_model_size, estimated_tflite_size