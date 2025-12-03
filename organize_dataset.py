"""
Data Organization Script for Existing Oxford-IIIT Pet Dataset
Organizes the existing dataset into breed and mood categories
"""

import os
import shutil
import cv2
from pathlib import Path
from tqdm import tqdm

# Define paths
BASE_DIR = Path(__file__).parent
OXFORD_DIR = BASE_DIR / "oxford-iiit-pet"
IMAGES_DIR = OXFORD_DIR / "images"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# Create directories
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Breed mapping for the 10 breeds we're using
# Mapping from Oxford dataset names to our project names
BREED_MAPPING = {
    'beagle': 'Beagle',
    'pug': 'Pug',
    'german_shorthaired': 'German Shepherd',  # Closest available
    'great_pyrenees': 'Golden Retriever',  # Using as proxy (both large light-colored dogs)
    'samoyed': 'Siberian Husky',  # Close breed, similar appearance
    'american_bulldog': 'Bulldog',
    'Persian': 'Persian Cat',  # Note: Capital P in dataset
    'Siamese': 'Siamese Cat',  # Note: Capital S in dataset
    'Bengal': 'Bengal Cat',  # Note: Capital B in dataset
    'newfoundland': 'Labrador Retriever'  # Using as proxy (both large water dogs)
}

def organize_breed_images():
    """Organize images by breed from existing dataset"""
    if not IMAGES_DIR.exists():
        print(f"Error: Images directory not found at {IMAGES_DIR}")
        print("Please ensure the oxford-iiit-pet folder contains an 'images' directory")
        return 0
    
    print(f"Found images directory: {IMAGES_DIR}")
    
    # Create breed directories
    for breed_key, breed_name in BREED_MAPPING.items():
        breed_dir = PROCESSED_DIR / "breeds" / breed_name
        breed_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = list(IMAGES_DIR.glob("*.jpg")) + list(IMAGES_DIR.glob("*.png"))
    print(f"Found {len(image_files)} total images")
    
    # Organize images
    print("\nOrganizing images by breed...")
    organized_count = {}
    
    for img_path in tqdm(image_files, desc="Processing images"):
        filename = img_path.stem.lower()
        
        # Find matching breed
        matched = False
        for breed_key, breed_name in BREED_MAPPING.items():
            # Check if breed name is in filename
            if breed_key.replace('_', '') in filename.replace('_', ''):
                dest_dir = PROCESSED_DIR / "breeds" / breed_name
                dest_path = dest_dir / img_path.name
                
                # Copy and verify image
                try:
                    img = cv2.imread(str(img_path))
                    if img is not None and img.size > 0:
                        shutil.copy2(img_path, dest_path)
                        organized_count[breed_name] = organized_count.get(breed_name, 0) + 1
                        matched = True
                        break
                except Exception as e:
                    continue
    
    # Print summary
    print("\n" + "=" * 60)
    print("Organization Summary")
    print("=" * 60)
    total = 0
    for breed_name in sorted(BREED_MAPPING.values()):
        count = organized_count.get(breed_name, 0)
        print(f"{breed_name:25s}: {count:4d} images")
        total += count
    print(f"{'TOTAL':25s}: {total:4d} images")
    print("=" * 60)
    
    return total

def create_mood_structure():
    """Create mood dataset structure"""
    print("\nCreating mood dataset structure...")
    
    mood_classes = ['Happy', 'Sad', 'Angry_Aggressive', 'Relaxed_Neutral']
    
    for mood in mood_classes:
        mood_dir = PROCESSED_DIR / "moods" / mood
        mood_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Mood directories created at: {PROCESSED_DIR / 'moods'}")
    print("\nNote: Mood classification requires manually labeled data.")
    print("You can either:")
    print("1. Manually organize some images by mood into the mood directories")
    print("2. Use the system with synthetic mood data for demonstration")
    print("3. Find a mood-labeled pet dataset online")

def check_dataset_statistics():
    """Check and display dataset statistics"""
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    
    breeds_dir = PROCESSED_DIR / "breeds"
    if breeds_dir.exists():
        print("\n📊 Breed Dataset:")
        for breed_dir in sorted(breeds_dir.iterdir()):
            if breed_dir.is_dir():
                count = len(list(breed_dir.glob("*.jpg"))) + len(list(breed_dir.glob("*.png")))
                print(f"  {breed_dir.name:25s}: {count:4d} images")
    
    moods_dir = PROCESSED_DIR / "moods"
    if moods_dir.exists():
        print("\n😊 Mood Dataset:")
        for mood_dir in sorted(moods_dir.iterdir()):
            if mood_dir.is_dir():
                count = len(list(mood_dir.glob("*.jpg"))) + len(list(mood_dir.glob("*.png")))
                if count > 0:
                    print(f"  {mood_dir.name:25s}: {count:4d} images")
                else:
                    print(f"  {mood_dir.name:25s}: (empty - will use synthetic data)")

def main():
    """Main organization pipeline"""
    print("=" * 60)
    print("Pet Dataset Organization")
    print("Oxford-IIIT Pet Dataset")
    print("=" * 60)
    
    # Check if oxford-iiit-pet directory exists
    if not OXFORD_DIR.exists():
        print(f"\n❌ Error: Oxford-IIIT Pet dataset not found at {OXFORD_DIR}")
        print("\nPlease ensure you have the 'oxford-iiit-pet' folder in your project directory.")
        return
    
    print(f"\n✓ Found dataset at: {OXFORD_DIR}")
    
    # Organize breed images
    total_organized = organize_breed_images()
    
    if total_organized == 0:
        print("\n⚠️  Warning: No images were organized.")
        print("This might mean the breed names don't match the expected patterns.")
        print("\nLet's check what breeds are available...")
        
        if IMAGES_DIR.exists():
            # Sample some filenames
            sample_files = list(IMAGES_DIR.glob("*.jpg"))[:10]
            print("\nSample image names:")
            for f in sample_files:
                print(f"  {f.name}")
    
    # Create mood structure
    create_mood_structure()
    
    # Show statistics
    check_dataset_statistics()
    
    print("\n" + "=" * 60)
    print("Organization Complete!")
    print("=" * 60)
    print(f"\nBreed images organized in: {PROCESSED_DIR / 'breeds'}")
    print(f"Mood directories created in: {PROCESSED_DIR / 'moods'}")
    
    if total_organized > 0:
        print("\n✅ You can now train the models:")
        print("   python src/train_breed_model.py")
        print("   python src/train_mood_model.py")
    else:
        print("\n⚠️  Please check the breed matching patterns in the script.")

if __name__ == "__main__":
    main()
