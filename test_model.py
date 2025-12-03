"""
Quick Test Script for Pet Breed & Mood Detection
Usage: python3 test_model.py <image_path>
"""

import sys
import cv2
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))
from src.predict import PetPredictor


def test_single_image(image_path):
    """Test the model on a single image"""
    print("=" * 60)
    print("🐾 Pet Breed & Mood Detection - Test")
    print("=" * 60)
    
    # Load the predictor
    print("\n📦 Loading models...")
    try:
        predictor = PetPredictor()
        print("✅ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return
    
    # Load the image
    print(f"\n📸 Loading image: {image_path}")
    img = cv2.imread(str(image_path))
    
    if img is None:
        print(f"❌ Error: Could not load image from {image_path}")
        return
    
    print(f"✅ Image loaded: {img.shape[1]}x{img.shape[0]} pixels")
    
    # Make prediction
    print("\n🔮 Making predictions...")
    try:
        results = predictor.predict(img)
        
        breed = results['breed']
        mood = results['mood']
        breed_confidence = results['breed_confidence']
        mood_confidence = results['mood_confidence']
        
        print("\n" + "=" * 60)
        print("📊 PREDICTION RESULTS")
        print("=" * 60)
        print(f"\n🐶 BREED: {breed}")
        print(f"   Confidence: {breed_confidence:.1f}%")
        print(f"\n😊 MOOD: {mood}")
        print(f"   Confidence: {mood_confidence:.1f}%")
        print("=" * 60)
        
        # Get top 5 breeds
        print("\n📈 Top 5 Breed Predictions:")
        top_breeds = predictor.get_top_predictions(img, top_k=5)
        for i, (b, conf) in enumerate(top_breeds, 1):
            bar = "█" * int(conf / 2)  # Visual bar
            print(f"   {i}. {b:20s} {conf:5.1f}% {bar}")
        
        print("\n✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()


def test_sample_images():
    """Test on sample images from the dataset"""
    print("=" * 60)
    print("🐾 Testing on Sample Dataset Images")
    print("=" * 60)
    
    data_dir = Path(__file__).parent / "data" / "processed" / "breeds"
    
    if not data_dir.exists():
        print(f"❌ Dataset directory not found: {data_dir}")
        return
    
    # Load predictor
    print("\n📦 Loading models...")
    try:
        predictor = PetPredictor()
        print("✅ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return
    
    # Test one image from each breed
    breed_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    print(f"\n🧪 Testing {len(breed_dirs)} breeds...\n")
    
    correct = 0
    total = 0
    
    for breed_dir in sorted(breed_dirs):
        breed_name = breed_dir.name
        
        # Get first image
        images = list(breed_dir.glob("*.jpg")) + list(breed_dir.glob("*.png"))
        if not images:
            continue
        
        img_path = images[0]
        img = cv2.imread(str(img_path))
        
        if img is None:
            continue
        
        # Predict
        try:
            results = predictor.predict(img)
            
            breed = results['breed']
            breed_conf = results['breed_confidence']
            
            is_correct = breed == breed_name
            symbol = "✅" if is_correct else "❌"
            
            print(f"{symbol} True: {breed_name:20s} | Predicted: {breed:20s} ({breed_conf:.1f}%)")
            
            if is_correct:
                correct += 1
            total += 1
            
        except Exception as e:
            print(f"❌ Error testing {breed_name}: {e}")
    
    # Summary
    accuracy = (correct / total * 100) if total > 0 else 0
    print("\n" + "=" * 60)
    print(f"📊 RESULTS: {correct}/{total} correct ({accuracy:.1f}% accuracy)")
    print("=" * 60)


def main():
    """Main function"""
    if len(sys.argv) > 1:
        # Test on provided image
        image_path = sys.argv[1]
        test_single_image(image_path)
    else:
        # Test on sample images from dataset
        print("\n💡 Usage: python3 test_model.py <image_path>")
        print("   Or run without arguments to test on dataset samples\n")
        
        response = input("Would you like to test on sample dataset images? (y/n): ")
        if response.lower() == 'y':
            test_sample_images()
        else:
            print("\n👋 Provide an image path to test!")
            print("   Example: python3 test_model.py /path/to/dog.jpg")


if __name__ == "__main__":
    main()
