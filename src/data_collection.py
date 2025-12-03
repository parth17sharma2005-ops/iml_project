"""
Data Collection Module
Downloads and organizes the Oxford-IIIT Pet Dataset
"""

import os
import urllib.request
import tarfile
import shutil
from pathlib import Path
import cv2
from tqdm import tqdm

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Create directories
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Oxford-IIIT Pet Dataset URLs
IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ANNOTATIONS_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz"

# Breed mapping for the 10 breeds we're using
BREED_MAPPING = {
    'beagle': 'Beagle',
    'pug': 'Pug',
    'german_shepherd': 'German Shepherd',
    'golden_retriever': 'Golden Retriever',
    'siberian_husky': 'Siberian Husky',
    'english_bulldog': 'Bulldog',
    'persian': 'Persian Cat',
    'siamese': 'Siamese Cat',
    'bengal': 'Bengal Cat',
    'labrador_retriever': 'Labrador Retriever'
}

def download_file(url, destination):
    """Download file with progress bar"""
    print(f"Downloading {url}...")
    try:
        with tqdm(unit='B', unit_scale=True, unit_divisor=1024, miniters=1) as t:
            urllib.request.urlretrieve(url, destination, reporthook=lambda b, bsize, tsize: t.update(bsize))
        print(f"Downloaded to {destination}")
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

def extract_tar_gz(tar_path, extract_path):
    """Extract tar.gz file"""
    print(f"Extracting {tar_path}...")
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(extract_path)
        print(f"Extracted to {extract_path}")
        return True
    except Exception as e:
        print(f"Error extracting {tar_path}: {e}")
        return False

def organize_breed_images():
    """Organize images by breed"""
    images_dir = RAW_DIR / "images"
    
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        return
    
    # Create breed directories
    for breed_key, breed_name in BREED_MAPPING.items():
        breed_dir = PROCESSED_DIR / "breeds" / breed_name
        breed_dir.mkdir(parents=True, exist_ok=True)
    
    # Organize images
    print("Organizing images by breed...")
    image_files = list(images_dir.glob("*.jpg"))
    
    for img_path in tqdm(image_files):
        filename = img_path.stem.lower()
        
        # Find matching breed
        for breed_key, breed_name in BREED_MAPPING.items():
            if breed_key.replace('_', '') in filename.replace('_', ''):
                dest_dir = PROCESSED_DIR / "breeds" / breed_name
                dest_path = dest_dir / img_path.name
                
                # Copy and verify image
                try:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        shutil.copy2(img_path, dest_path)
                except Exception as e:
                    print(f"Error processing {img_path.name}: {e}")
                break

def create_mood_structure():
    """Create mood dataset structure (to be filled manually)"""
    print("Creating mood dataset structure...")
    
    mood_classes = ['Happy', 'Sad', 'Angry_Aggressive', 'Relaxed_Neutral']
    
    for mood in mood_classes:
        mood_dir = PROCESSED_DIR / "moods" / mood
        mood_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Mood directories created at: {PROCESSED_DIR / 'moods'}")
    print("Please manually organize pet images by mood into these directories.")

def download_dataset():
    """Main function to download and organize dataset"""
    print("=" * 60)
    print("Pet Dataset Collection")
    print("=" * 60)
    
    # Download images
    images_tar = RAW_DIR / "images.tar.gz"
    if not images_tar.exists():
        if download_file(IMAGES_URL, images_tar):
            extract_tar_gz(images_tar, RAW_DIR)
    else:
        print(f"Images already downloaded: {images_tar}")
    
    # Download annotations
    annotations_tar = RAW_DIR / "annotations.tar.gz"
    if not annotations_tar.exists():
        if download_file(ANNOTATIONS_URL, annotations_tar):
            extract_tar_gz(annotations_tar, RAW_DIR)
    else:
        print(f"Annotations already downloaded: {annotations_tar}")
    
    # Organize images by breed
    organize_breed_images()
    
    # Create mood structure
    create_mood_structure()
    
    print("\n" + "=" * 60)
    print("Dataset collection complete!")
    print("=" * 60)
    print(f"Breed images organized in: {PROCESSED_DIR / 'breeds'}")
    print(f"Mood directories created in: {PROCESSED_DIR / 'moods'}")
    print("\nNote: You'll need to manually organize images by mood,")
    print("or use additional labeled mood datasets.")

if __name__ == "__main__":
    download_dataset()
