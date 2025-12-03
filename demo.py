"""
Demo script to test the entire pipeline without training
Creates sample predictions to demonstrate the system
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent / "src"))

from src.preprocessing import ImagePreprocessor
from src.feature_extraction import FeatureExtractor


def create_sample_pet_image():
    """Create a sample pet-like image for demo"""
    # Create a simple synthetic pet image
    img = np.ones((512, 512, 3), dtype=np.uint8) * 200
    
    # Add some random "fur" texture
    noise = np.random.randint(-30, 30, (512, 512, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add a simple "face" shape
    center = (256, 256)
    # Face oval
    cv2.ellipse(img, center, (150, 180), 0, 0, 360, (180, 140, 100), -1)
    
    # Eyes
    cv2.circle(img, (220, 220), 20, (50, 50, 50), -1)
    cv2.circle(img, (292, 220), 20, (50, 50, 50), -1)
    
    # Nose
    cv2.circle(img, (256, 270), 15, (100, 80, 80), -1)
    
    # Mouth
    cv2.ellipse(img, (256, 290), (40, 20), 0, 0, 180, (80, 60, 60), 2)
    
    return img


def demo_preprocessing():
    """Demonstrate preprocessing capabilities"""
    print("=" * 60)
    print("DEMO: Image Preprocessing")
    print("=" * 60)
    
    # Create sample image
    img = create_sample_pet_image()
    
    # Initialize preprocessor
    preprocessor = ImagePreprocessor()
    
    # Show preprocessing steps
    print("\nPreprocessing steps:")
    print("1. Original image shape:", img.shape)
    
    resized = preprocessor.resize_image(img)
    print("2. After resize:", resized.shape)
    
    gray = preprocessor.convert_to_grayscale(resized)
    print("3. Grayscale shape:", gray.shape)
    
    enhanced = preprocessor.enhance_contrast(resized)
    print("4. Contrast enhanced")
    
    # Visualize
    print("\nGenerating visualization...")
    preprocessor.visualize_preprocessing(img, save_path="preprocessing_demo.png")
    print("✓ Saved visualization to: preprocessing_demo.png")


def demo_feature_extraction():
    """Demonstrate feature extraction"""
    print("\n" + "=" * 60)
    print("DEMO: Feature Extraction")
    print("=" * 60)
    
    # Create sample image
    img = create_sample_pet_image()
    
    # Initialize preprocessor and extractor
    preprocessor = ImagePreprocessor()
    extractor = FeatureExtractor()
    
    # Preprocess
    img = preprocessor.preprocess_pipeline(img)
    
    # Extract features
    print("\nExtracting features:")
    
    hog_features = extractor.extract_hog_features(img)
    print(f"1. HOG features: {hog_features.shape}")
    
    lbp_features = extractor.extract_lbp_features(img)
    print(f"2. LBP features: {lbp_features.shape}")
    
    color_features = extractor.extract_color_histogram(img)
    print(f"3. Color histogram: {color_features.shape}")
    
    hsv_features = extractor.extract_hsv_histogram(img)
    print(f"4. HSV histogram: {hsv_features.shape}")
    
    haar_features = extractor.detect_haar_features(img)
    print(f"5. Haar features: {haar_features.shape}")
    
    combined = extractor.extract_combined_features(img)
    print(f"\nCombined feature vector: {combined.shape}")
    print(f"Total features: {combined.shape[0]}")
    
    # Visualize
    print("\nGenerating feature visualization...")
    extractor.visualize_features(img, save_path="features_demo.png")
    print("✓ Saved visualization to: features_demo.png")


def demo_system_overview():
    """Print system overview"""
    print("\n" + "=" * 60)
    print("PET BREED AND MOOD DETECTION SYSTEM")
    print("=" * 60)
    
    print("\n📋 PROJECT OVERVIEW")
    print("-" * 60)
    print("Title: Pet Breed and Mood Detection using ML")
    print("Team: Parth Sharma, Aritra Ray, Kabir Anand, Manjeet Roy")
    print("Department: Electronics and Telecommunication Engineering")
    
    print("\n🎯 OBJECTIVES")
    print("-" * 60)
    print("✓ Classify 10 pet breeds using classical ML")
    print("✓ Detect 4 mood states")
    print("✓ Use handcrafted features (no CNN)")
    print("✓ Apply SVM, KNN, Random Forest, Decision Tree")
    print("✓ Build user-friendly web interface")
    
    print("\n🐾 BREED CLASSES (10)")
    print("-" * 60)
    breeds = [
        "1. Labrador Retriever", "2. German Shepherd", "3. Golden Retriever",
        "4. Pug", "5. Beagle", "6. Siberian Husky", "7. Bulldog",
        "8. Persian Cat", "9. Siamese Cat", "10. Bengal Cat"
    ]
    for breed in breeds:
        print(f"  {breed}")
    
    print("\n😊 MOOD CLASSES (4)")
    print("-" * 60)
    moods = ["1. Happy", "2. Sad", "3. Angry/Aggressive", "4. Relaxed/Neutral"]
    for mood in moods:
        print(f"  {mood}")
    
    print("\n🔧 FEATURES USED")
    print("-" * 60)
    print("  • HOG (Histogram of Oriented Gradients)")
    print("  • LBP (Local Binary Patterns)")
    print("  • Color Histograms (RGB & HSV)")
    print("  • Haar Cascade Features")
    print("  • Edge Detection Features")
    
    print("\n🤖 ML ALGORITHMS")
    print("-" * 60)
    print("  Breed Classification: SVM, Random Forest, KNN")
    print("  Mood Classification: SVM, Decision Tree, Naive Bayes")
    
    print("\n📊 EXPECTED RESULTS")
    print("-" * 60)
    print("  Breed Detection Accuracy: 80-90%")
    print("  Mood Detection Accuracy: 75-85%")
    print("  Processing Time: <0.5s per image")
    
    print("\n📱 APPLICATIONS")
    print("-" * 60)
    print("  • Veterinary hospitals and clinics")
    print("  • Smart pet monitoring systems")
    print("  • Animal shelters and adoption centers")
    print("  • Behavior analysis for trainers")
    print("  • Wildlife monitoring")
    
    print("\n🚀 GETTING STARTED")
    print("-" * 60)
    print("  1. Install dependencies: pip install -r requirements.txt")
    print("  2. Download dataset: python src/data_collection.py")
    print("  3. Train breed model: python src/train_breed_model.py")
    print("  4. Train mood model: python src/train_mood_model.py")
    print("  5. Run web app: streamlit run app.py")
    
    print("\n" + "=" * 60)


def main():
    """Run all demos"""
    # System overview
    demo_system_overview()
    
    # Preprocessing demo
    demo_preprocessing()
    
    # Feature extraction demo
    demo_feature_extraction()
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  • preprocessing_demo.png")
    print("  • features_demo.png")
    print("\nNext steps:")
    print("  1. Review the generated visualizations")
    print("  2. Download the dataset using data_collection.py")
    print("  3. Train the models")
    print("  4. Launch the web application")
    print("\nFor more information, see QUICKSTART.md")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
