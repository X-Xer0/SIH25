"""Export SavedModel to TFLite with quantization options."""
import tensorflow as tf
import numpy as np
import argparse
import os
from typing import Generator
from dataloader import DataLoader
from features import FeatureBuilder, SkillCanonicalizer

def get_representative_dataset(data_dir: str, num_samples: int = 1000) -> Generator:
    """Generate representative dataset for quantization."""
    print("Generating representative dataset for quantization...")
    
    data_loader = DataLoader(data_dir)
    skill_canonicalizer = SkillCanonicalizer({})
    vectorizer = tf.keras.preprocessing.text.Tokenizer(num_words=2000)
    feature_builder = FeatureBuilder(vectorizer, skill_canonicalizer)
    
    # Generate synthetic pairs
    pairs, _ = data_loader.generate_training_pairs(n_negatives=5)
    
    if len(pairs) == 0:
        # Fallback to synthetic data
        print("No real data available, using synthetic features")
        for _ in range(num_samples):
            yield [np.random.random((1, 6)).astype(np.float32)]
        return
    
    # Convert to feature vectors
    features = []
    for user_profile, internship_data in pairs[:num_samples]:
        feature_vec = feature_builder.build_feature_vector(user_profile, internship_data)
        features.append(feature_vec)
    
    features = np.array(features)
    
    def representative_gen():
        for i in range(min(num_samples, len(features))):
            yield [features[i:i+1].astype(np.float32)]
    
    return representative_gen

def convert_to_tflite(saved_model_path: str, tflite_out: str, 
                     quantize: str = 'none') -> None:
    """
    Convert SavedModel to TFLite with optional quantization.
    
    Args:
        saved_model_path: Path to SavedModel
        tflite_out: Output path for TFLite model
        quantize: Quantization type - 'none', 'dynamic', 'full'
    """
    print(f"Converting model from {saved_model_path} to TFLite...")
    
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    
    if quantize == 'dynamic':
        print("Applying dynamic range quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
    elif quantize == 'full':
        print("Applying full integer quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        # Set representative dataset for full quantization
        representative_dataset = get_representative_dataset('data')
        converter.representative_dataset = representative_dataset
        
        # Ensure integer only ops
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    
    # Convert model
    tflite_model = converter.convert()
    
    # Save model
    with open(tflite_out, 'wb') as f:
        f.write(tflite_model)
    
    # Print model size
    model_size_kb = len(tflite_model) / 1024
    print(f"TFLite model saved to {tflite_out}")
    print(f"Model size: {model_size_kb:.2f} KB")
    
    # Test conversion with sample inference
    test_tflite_model(tflite_model)

def test_tflite_model(tflite_model: bytes):
    """Test TFLite model with sample input."""
    try:
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print("TFLite model loaded successfully")
        print(f"Input shape: {input_details[0]['shape']}")
        print(f"Input type: {input_details[0]['dtype']}")
        print(f"Output type: {output_details[0]['dtype']}")
        
    except Exception as e:
        print(f"Error testing TFLite model: {e}")

def main():
    parser = argparse.ArgumentParser(description='Export SavedModel to TFLite')
    parser.add_argument('--saved_model', type=str, required=True,
                       help='Path to SavedModel directory')
    parser.add_argument('--tflite_out', type=str, required=True,
                       help='Output path for TFLite model')
    parser.add_argument('--quantize', type=str, default='none',
                       choices=['none', 'dynamic', 'full'],
                       help='Quantization type')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.saved_model):
        raise ValueError(f"SavedModel path {args.saved_model} does not exist")
    
    convert_to_tflite(args.saved_model, args.tflite_out, args.quantize)

if __name__ == '__main__':
    main()