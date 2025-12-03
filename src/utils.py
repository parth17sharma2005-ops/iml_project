"""
Utility functions for the project
"""

import os
import json
import numpy as np
from pathlib import Path
import cv2


def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    Path(directory).mkdir(parents=True, exist_ok=True)


def load_config(config_path='config.json'):
    """Load configuration from JSON file"""
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def save_config(config, config_path='config.json'):
    """Save configuration to JSON file"""
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)


def resize_with_aspect_ratio(image, width=None, height=None, inter=cv2.INTER_AREA):
    """
    Resize image while maintaining aspect ratio
    """
    dim = None
    (h, w) = image.shape[:2]

    if width is None and height is None:
        return image

    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))

    return cv2.resize(image, dim, interpolation=inter)


def get_image_stats(image):
    """Get basic statistics about an image"""
    stats = {
        'shape': image.shape,
        'dtype': str(image.dtype),
        'min': np.min(image),
        'max': np.max(image),
        'mean': np.mean(image),
        'std': np.std(image)
    }
    return stats


def validate_image(image_path):
    """Validate if image file is readable"""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return False, "Cannot read image"
        if img.size == 0:
            return False, "Empty image"
        return True, "Valid image"
    except Exception as e:
        return False, str(e)


def count_images_in_directory(directory, extensions=['.jpg', '.jpeg', '.png']):
    """Count images in a directory"""
    count = 0
    for ext in extensions:
        count += len(list(Path(directory).glob(f'*{ext}')))
        count += len(list(Path(directory).glob(f'*{ext.upper()}')))
    return count


def get_dataset_summary(data_dir):
    """Get summary of dataset"""
    summary = {}
    
    if not Path(data_dir).exists():
        return summary
    
    for class_dir in Path(data_dir).iterdir():
        if class_dir.is_dir():
            count = count_images_in_directory(class_dir)
            summary[class_dir.name] = count
    
    return summary


def print_dataset_info(breed_dir, mood_dir):
    """Print information about the dataset"""
    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)
    
    # Breed dataset
    if Path(breed_dir).exists():
        print("\n📊 BREED DATASET")
        print("-" * 60)
        breed_summary = get_dataset_summary(breed_dir)
        total_breed = 0
        for breed, count in sorted(breed_summary.items()):
            print(f"  {breed:25s}: {count:4d} images")
            total_breed += count
        print(f"  {'TOTAL':25s}: {total_breed:4d} images")
    else:
        print("\n⚠️  Breed dataset not found")
    
    # Mood dataset
    if Path(mood_dir).exists():
        print("\n😊 MOOD DATASET")
        print("-" * 60)
        mood_summary = get_dataset_summary(mood_dir)
        total_mood = 0
        for mood, count in sorted(mood_summary.items()):
            print(f"  {mood:25s}: {count:4d} images")
            total_mood += count
        print(f"  {'TOTAL':25s}: {total_mood:4d} images")
    else:
        print("\n⚠️  Mood dataset not found")
    
    print("\n" + "=" * 60)


def calculate_class_weights(y):
    """Calculate class weights for imbalanced datasets"""
    from collections import Counter
    import numpy as np
    
    class_counts = Counter(y)
    total = len(y)
    
    weights = {}
    for class_label, count in class_counts.items():
        weights[class_label] = total / (len(class_counts) * count)
    
    return weights


if __name__ == "__main__":
    # Test utilities
    from pathlib import Path
    
    BASE_DIR = Path(__file__).parent
    BREED_DIR = BASE_DIR / "data" / "processed" / "breeds"
    MOOD_DIR = BASE_DIR / "data" / "processed" / "moods"
    
    print_dataset_info(BREED_DIR, MOOD_DIR)
