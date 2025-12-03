"""
Prediction Module
Unified interface for breed and mood prediction
"""

import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from train_breed_model import BreedClassifier
from train_mood_model import MoodClassifier

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"


class PetPredictor:
    """Unified predictor for breed and mood"""
    
    def __init__(self):
        self.breed_classifier = None
        self.mood_classifier = None
        self.load_models()
    
    def load_models(self):
        """Load both trained models"""
        # Load breed classifier
        breed_model_path = MODEL_DIR / 'breed_classifier.pkl'
        if breed_model_path.exists():
            self.breed_classifier = BreedClassifier()
            self.breed_classifier.load_model('breed_classifier.pkl')
            print("Breed classifier loaded successfully")
        else:
            print(f"Warning: Breed model not found at {breed_model_path}")
            print("Please train the breed model first using train_breed_model.py")
        
        # Load mood classifier
        mood_model_path = MODEL_DIR / 'mood_classifier.pkl'
        if mood_model_path.exists():
            self.mood_classifier = MoodClassifier()
            self.mood_classifier.load_model('mood_classifier.pkl')
            print("Mood classifier loaded successfully")
        else:
            print(f"Warning: Mood model not found at {mood_model_path}")
            print("Please train the mood model first using train_mood_model.py")
    
    def predict(self, image_path):
        """
        Predict both breed and mood from an image
        
        Args:
            image_path: Path to image file or numpy array
            
        Returns:
            dict with breed, mood, and confidence scores
        """
        # Load image
        if isinstance(image_path, str) or isinstance(image_path, Path):
            image = cv2.imread(str(image_path))
        else:
            image = image_path
        
        if image is None:
            raise ValueError("Could not load image")
        
        results = {
            'breed': None,
            'breed_confidence': 0.0,
            'mood': None,
            'mood_confidence': 0.0,
            'error': None
        }
        
        # Predict breed
        if self.breed_classifier:
            try:
                breed, breed_conf = self.breed_classifier.predict(image)
                results['breed'] = breed
                results['breed_confidence'] = breed_conf
            except Exception as e:
                results['error'] = f"Breed prediction error: {str(e)}"
                print(results['error'])
        
        # Predict mood
        if self.mood_classifier:
            try:
                mood, mood_conf = self.mood_classifier.predict(image)
                results['mood'] = mood
                results['mood_confidence'] = mood_conf
            except Exception as e:
                if results['error']:
                    results['error'] += f" | Mood prediction error: {str(e)}"
                else:
                    results['error'] = f"Mood prediction error: {str(e)}"
                print(results['error'])
        
        return results
    
    def predict_breed_only(self, image):
        """Predict only breed"""
        if not self.breed_classifier:
            return None, 0.0
        return self.breed_classifier.predict(image)
    
    def predict_mood_only(self, image):
        """Predict only mood"""
        if not self.mood_classifier:
            return None, 0.0
        return self.mood_classifier.predict(image)
    
    def get_top_predictions(self, image, top_k=5):
        """
        Get top K breed predictions with confidence scores
        
        Args:
            image: Input image (path or numpy array)
            top_k: Number of top predictions to return
            
        Returns:
            List of tuples (breed_name, confidence)
        """
        if not self.breed_classifier:
            return []
        
        # Load image if path
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
        
        if image is None:
            return []
        
        # Preprocess
        img = self.breed_classifier.preprocessor.preprocess_pipeline(image)
        
        # Extract features
        if self.breed_classifier.feature_type == 'combined':
            features = self.breed_classifier.feature_extractor.extract_combined_features(img)
        else:
            features = self.breed_classifier.feature_extractor.extract_hog_features(img)
        
        # Scale features
        features_scaled = self.breed_classifier.scaler.transform([features])
        
        # Get probabilities for all classes
        if hasattr(self.breed_classifier.model, 'predict_proba'):
            probabilities = self.breed_classifier.model.predict_proba(features_scaled)[0]
        elif hasattr(self.breed_classifier.model, 'decision_function'):
            # For SVM with decision_function
            decision_scores = self.breed_classifier.model.decision_function(features_scaled)[0]
            # Convert to probabilities using softmax
            exp_scores = np.exp(decision_scores - np.max(decision_scores))
            probabilities = exp_scores / exp_scores.sum()
        else:
            return []
        
        # Get breed names
        breed_names = self.breed_classifier.label_encoder.classes_
        
        # Sort by probability
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        
        top_predictions = [
            (breed_names[idx], probabilities[idx] * 100)
            for idx in top_indices
        ]
        
        return top_predictions


def test_prediction():
    """Test prediction on sample images"""
    import matplotlib.pyplot as plt
    
    print("Testing Pet Predictor...")
    
    predictor = PetPredictor()
    
    # Test with random image
    sample_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    results = predictor.predict(sample_image)
    
    print("\nPrediction Results:")
    print(f"Breed: {results['breed']} (Confidence: {results['breed_confidence']:.2f}%)")
    print(f"Mood: {results['mood']} (Confidence: {results['mood_confidence']:.2f}%)")
    
    if results['error']:
        print(f"Errors: {results['error']}")


if __name__ == "__main__":
    test_prediction()
