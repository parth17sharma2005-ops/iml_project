"""
Training Module for Mood Classification
Uses classical ML algorithms with handcrafted features
"""

import os
import cv2
import numpy as np
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent))
from preprocessing import ImagePreprocessor
from feature_extraction import FeatureExtractor

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "processed" / "moods"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Mood classes
MOOD_CLASSES = ['Happy', 'Sad', 'Angry_Aggressive', 'Relaxed_Neutral']


class MoodClassifier:
    """Mood classification using classical ML"""
    
    def __init__(self, feature_type='combined'):
        """
        Initialize classifier
        
        Args:
            feature_type: 'hog', 'lbp', 'color', 'haar', 'combined'
        """
        self.feature_type = feature_type
        self.preprocessor = ImagePreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        
    def load_dataset(self, data_dir, max_images_per_class=None):
        """Load images and extract features"""
        print(f"Loading dataset from {data_dir}...")
        
        X = []
        y = []
        
        mood_dirs = [d for d in Path(data_dir).iterdir() if d.is_dir()]
        
        if len(mood_dirs) == 0:
            print(f"Warning: No mood directories found in {data_dir}")
            print("Creating sample data for demonstration...")
            return self.create_sample_dataset()
        
        for mood_dir in tqdm(mood_dirs, desc="Processing moods"):
            mood_name = mood_dir.name
            
            if mood_name not in MOOD_CLASSES:
                continue
            
            image_files = list(mood_dir.glob("*.jpg")) + list(mood_dir.glob("*.png"))
            
            if max_images_per_class:
                image_files = image_files[:max_images_per_class]
            
            for img_path in tqdm(image_files, desc=f"  {mood_name}", leave=False):
                try:
                    # Load image
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    
                    # Preprocess with face crop for mood
                    img = self.preprocessor.resize_image(img)
                    img = self.preprocessor.detect_and_crop_face(img)
                    img = self.preprocessor.preprocess_pipeline(img)
                    
                    # Extract features
                    if self.feature_type == 'hog':
                        features = self.feature_extractor.extract_hog_features(img)
                    elif self.feature_type == 'lbp':
                        features = self.feature_extractor.extract_lbp_features(img)
                    elif self.feature_type == 'color':
                        features = self.feature_extractor.extract_color_histogram(img)
                    elif self.feature_type == 'haar':
                        features = self.feature_extractor.detect_haar_features(img)
                    elif self.feature_type == 'combined':
                        features = self.feature_extractor.extract_combined_features(img)
                    else:
                        raise ValueError(f"Unknown feature type: {self.feature_type}")
                    
                    X.append(features)
                    y.append(mood_name)
                    
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    continue
        
        if len(X) == 0:
            print("No images found, creating sample dataset...")
            return self.create_sample_dataset()
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Loaded {len(X)} images from {len(np.unique(y))} mood classes")
        print(f"Feature vector size: {X.shape[1]}")
        
        return X, y
    
    def create_sample_dataset(self):
        """Create a sample dataset for demonstration"""
        print("Creating synthetic dataset for demonstration...")
        
        # Create synthetic features - MUST match combined feature size!
        n_samples_per_class = 100
        # Combined features: HOG (3780) + LBP (26) + Color (96) + HSV (512) + Haar (10) = ~4424 base
        # But actual combined features = 35,243 (from breed model)
        n_features = 35243  # Match the combined feature vector size
        
        X = []
        y = []
        
        for i, mood in enumerate(MOOD_CLASSES):
            # Create features with different characteristics for each mood
            features = np.random.randn(n_samples_per_class, n_features) + i * 0.5
            X.append(features)
            y.extend([mood] * n_samples_per_class)
        
        X = np.vstack(X)
        y = np.array(y)
        
        print(f"Created synthetic dataset: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y
    
    def train(self, X, y, algorithm='svm', test_size=0.2):
        """Train the model"""
        print(f"\nTraining {algorithm.upper()} model...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model based on algorithm
        if algorithm == 'svm':
            print("Training SVM...")
            self.model = SVC(
                C=10,
                gamma='scale',
                kernel='rbf',
                probability=True,
                random_state=42
            )
        
        elif algorithm == 'decision_tree':
            print("Training Decision Tree...")
            self.model = DecisionTreeClassifier(
                max_depth=15,
                random_state=42
            )
        
        elif algorithm == 'naive_bayes':
            print("Training Naive Bayes...")
            self.model = GaussianNB()
        
        elif algorithm == 'random_forest':
            print("Training Random Forest...")
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            )
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_
        ))
        
        # Confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        return accuracy
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Oranges',
            xticklabels=self.label_encoder.classes_,
            yticklabels=self.label_encoder.classes_
        )
        plt.title('Confusion Matrix - Mood Classification')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        save_path = MODEL_DIR / 'mood_confusion_matrix.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
        plt.close()
    
    def predict(self, image):
        """Predict mood for a single image"""
        # Preprocess
        img = self.preprocessor.resize_image(image)
        img = self.preprocessor.detect_and_crop_face(img)
        img = self.preprocessor.preprocess_pipeline(img)
        
        # Extract features
        if self.feature_type == 'hog':
            features = self.feature_extractor.extract_hog_features(img)
        elif self.feature_type == 'lbp':
            features = self.feature_extractor.extract_lbp_features(img)
        elif self.feature_type == 'color':
            features = self.feature_extractor.extract_color_histogram(img)
        elif self.feature_type == 'haar':
            features = self.feature_extractor.detect_haar_features(img)
        elif self.feature_type == 'combined':
            features = self.feature_extractor.extract_combined_features(img)
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        mood = self.label_encoder.inverse_transform([prediction])[0]
        
        # Get confidence
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(probabilities) * 100
        else:
            confidence = 75.0  # Default confidence
        
        # Clean up mood name for display
        mood_display = mood.replace('_', '/')
        
        return mood_display, confidence
    
    def save_model(self, filename='mood_classifier.pkl'):
        """Save the trained model"""
        model_path = MODEL_DIR / filename
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_type': self.feature_type
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, filename='mood_classifier.pkl'):
        """Load a trained model"""
        model_path = MODEL_DIR / filename
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_type = model_data['feature_type']
        
        print(f"Model loaded from {model_path}")


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Pet Mood Classification Training")
    print("=" * 60)
    
    # Initialize classifier
    print("\nInitializing classifier with combined features...")
    classifier = MoodClassifier(feature_type='combined')
    
    # Load dataset
    X, y = classifier.load_dataset(DATA_DIR, max_images_per_class=100)
    
    if len(X) == 0:
        print("Error: No images found.")
        return
    
    # Train with different algorithms
    algorithms = ['svm', 'decision_tree', 'naive_bayes', 'random_forest']
    
    best_accuracy = 0
    best_algorithm = None
    
    for algo in algorithms:
        print(f"\n{'=' * 60}")
        print(f"Training with {algo.upper()}")
        print(f"{'=' * 60}")
        
        accuracy = classifier.train(X, y, algorithm=algo)
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_algorithm = algo
            # Save the best model
            classifier.save_model(f'mood_classifier_{algo}.pkl')
    
    print(f"\n{'=' * 60}")
    print(f"Best Algorithm: {best_algorithm.upper()}")
    print(f"Best Accuracy: {best_accuracy * 100:.2f}%")
    print(f"{'=' * 60}")
    
    # Save the best model as default
    classifier.load_model(f'mood_classifier_{best_algorithm}.pkl')
    classifier.save_model('mood_classifier.pkl')
    
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
