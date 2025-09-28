"""Training loop for student model with evaluation and checkpointing."""
import tensorflow as tf
import numpy as np
import argparse
import os
from typing import Tuple, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, ndcg_score
import json

from model import create_student_model, compile_model, calculate_model_size
from features import FeatureBuilder, SkillCanonicalizer
from dataloader import DataLoader

class RankingTrainer:
    """Handles training and evaluation of the ranking model."""
    
    def __init__(self, data_dir: str, save_dir: str):
        self.data_dir = data_dir
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Initialize components
        self.data_loader = DataLoader(data_dir)
        self.skill_canonicalizer = self._load_skill_taxonomy()
        self.vectorizer = tf.keras.preprocessing.text.Tokenizer(num_words=2000)
        self.feature_builder = FeatureBuilder(self.vectorizer, self.skill_canonicalizer)
        
    def _load_skill_taxonomy(self) -> SkillCanonicalizer:
        """Load or create skill taxonomy."""
        # Sample skill taxonomy - in production this would be loaded from file
        taxonomy = {
            "python": ["python", "python3", "python programming"],
            "machine learning": ["ml", "machine learning", "ai/ml"],
            "data analysis": ["data analytics", "data analysis", "analytics"],
            "sql": ["sql", "mysql", "postgresql", "database"],
            "web development": ["web dev", "web development", "frontend"],
            "java": ["java", "java programming", "core java"]
        }
        return SkillCanonicalizer(taxonomy)
    
    def prepare_features(self, pairs: np.ndarray) -> np.ndarray:
        """Convert (user, internship) pairs to feature vectors."""
        features = []
        for user_profile, internship_data in pairs:
            feature_vec = self.feature_builder.build_feature_vector(
                user_profile, internship_data
            )
            features.append(feature_vec)
        
        return np.array(features)
    
    def train(self, epochs: int = 50, batch_size: int = 128, 
              validation_split: float = 0.2) -> Dict[str, Any]:
        """Train the student model."""
        # Load and prepare data
        print("Loading training data...")
        pairs, labels = self.data_loader.generate_training_pairs()
        
        print(f"Generated {len(pairs)} training pairs")
        if len(pairs) == 0:
            raise ValueError("No training data available")
        
        # Convert to feature vectors
        print("Converting to feature vectors...")
        X = self.prepare_features(pairs)
        y = labels
        
        # Split data (time-aware split would be better in production)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=(y > 0)
        )
        
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Create and compile model
        model = create_student_model(input_dim=X.shape[1])
        model = compile_model(model)
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=10, restore_best_weights=True, monitor='val_auc'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(self.save_dir, 'best_model.h5'),
                save_best_only=True, monitor='val_auc'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                factor=0.5, patience=5, min_lr=1e-6
            )
        ]
        
        # Train model
        print("Starting training...")
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate final model
        print("Evaluating model...")
        metrics = self.evaluate_model(model, X_val, y_val)
        
        # Save model and artifacts
        self.save_model_and_artifacts(model, metrics)
        
        return {
            'history': history.history,
            'metrics': metrics,
            'model_size': calculate_model_size(model)
        }
    
    def evaluate_model(self, model: tf.keras.Model, X_val: np.ndarray, 
                      y_val: np.ndarray) -> Dict[str, float]:
        """Comprehensive model evaluation."""
        # Predictions
        y_pred = model.predict(X_val, verbose=0).flatten()
        
        # Binary predictions for classification metrics
        y_pred_binary = (y_pred > 0.5).astype(int)
        y_val_binary = (y_val > 0).astype(int)
        
        # Classification metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val_binary, y_pred_binary, average='binary'
        )
        
        # Ranking metrics
        try:
            # For NDCG, we need to reshape for multiple samples per query
            # Here we treat each sample as independent for simplicity
            ndcg = ndcg_score([y_val_binary], [y_pred])
        except:
            ndcg = 0.0
        
        # Precision@K and Recall@K
        k = 5
        if len(y_pred) > k:
            top_k_indices = np.argsort(y_pred)[-k:][::-1]
            precision_at_k = np.mean(y_val_binary[top_k_indices])
            recall_at_k = np.sum(y_val_binary[top_k_indices]) / np.sum(y_val_binary)
        else:
            precision_at_k = recall_at_k = 0.0
        
        return {
            'accuracy': float(np.mean(y_pred_binary == y_val_binary)),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'auc': float(tf.keras.metrics.AUC()(y_val_binary, y_pred).numpy()),
            'ndcg': float(ndcg),
            f'precision@{k}': float(precision_at_k),
            f'recall@{k}': float(recall_at_k)
        }
    
    def save_model_and_artifacts(self, model: tf.keras.Model, metrics: Dict[str, float]):
        """Save model and training artifacts."""
        # Save metrics
        with open(os.path.join(self.save_dir, 'training_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save SavedModel format
        model.save(os.path.join(self.save_dir, 'saved_model'))
        
        # Save feature builder components
        import joblib
        joblib.dump(self.vectorizer, os.path.join(self.save_dir, 'tfidf_vectorizer.joblib'))
        
        print(f"Model and artifacts saved to {self.save_dir}")
        print("Final metrics:", metrics)

def main():
    parser = argparse.ArgumentParser(description='Train SaralIntern ranking model')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--save-dir', type=str, default='outputs', help='Save directory')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    
    # Train model
    trainer = RankingTrainer(args.data_dir, args.save_dir)
    results = trainer.train(epochs=args.epochs, batch_size=args.batch_size)
    
    print("Training completed successfully!")
    print(f"Model size: {results['model_size'][0]:.2f} MB (SavedModel)")
    print(f"Estimated TFLite size: {results['model_size'][1]:.2f} MB")

if __name__ == '__main__':
    main()