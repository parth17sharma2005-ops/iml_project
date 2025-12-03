"""
Image Preprocessing Module
Handles image preprocessing operations
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

class ImagePreprocessor:
    """Class for image preprocessing operations"""
    
    def __init__(self, target_size=(256, 256)):
        self.target_size = target_size
    
    def resize_image(self, image):
        """Resize image to target size"""
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)
    
    def convert_to_grayscale(self, image):
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def convert_to_hsv(self, image):
        """Convert image to HSV color space"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return image
    
    def apply_gaussian_blur(self, image, kernel_size=(5, 5)):
        """Apply Gaussian blur for noise reduction"""
        return cv2.GaussianBlur(image, kernel_size, 0)
    
    def apply_median_blur(self, image, kernel_size=5):
        """Apply median blur for noise reduction"""
        return cv2.medianBlur(image, kernel_size)
    
    def normalize_image(self, image):
        """Normalize image pixel values to [0, 1]"""
        return image.astype(np.float32) / 255.0
    
    def enhance_contrast(self, image):
        """Enhance image contrast using CLAHE"""
        if len(image.shape) == 3:
            # Apply CLAHE to each channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)
    
    def detect_and_crop_face(self, image):
        """
        Detect pet face using Haar Cascade
        Falls back to center crop if face not detected
        """
        # Load Haar Cascade for frontal face (works for some pets)
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        gray = self.convert_to_grayscale(image)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            # Crop to largest detected face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            # Add padding
            padding = int(0.2 * max(w, h))
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)
            return image[y:y+h, x:x+w]
        
        # Fallback: center crop
        h, w = image.shape[:2]
        crop_size = min(h, w)
        start_x = (w - crop_size) // 2
        start_y = (h - crop_size) // 2
        return image[start_y:start_y+crop_size, start_x:start_x+crop_size]
    
    def remove_background(self, image, method='grabcut'):
        """
        Remove background using GrabCut algorithm
        """
        if method == 'grabcut':
            mask = np.zeros(image.shape[:2], np.uint8)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            # Define rectangle around the pet (assuming center)
            h, w = image.shape[:2]
            rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))
            
            try:
                cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
                mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
                result = image * mask2[:, :, np.newaxis]
                return result
            except:
                return image
        
        return image
    
    def preprocess_pipeline(self, image, for_feature='all'):
        """
        Complete preprocessing pipeline
        
        Args:
            image: Input image
            for_feature: 'all', 'hog', 'lbp', 'color'
        """
        # Resize
        img = self.resize_image(image)
        
        # Denoise
        img = self.apply_gaussian_blur(img)
        
        # Enhance contrast
        img = self.enhance_contrast(img)
        
        return img
    
    def preprocess_for_hog(self, image):
        """Preprocess specifically for HOG feature extraction"""
        img = self.preprocess_pipeline(image)
        gray = self.convert_to_grayscale(img)
        return gray
    
    def preprocess_for_lbp(self, image):
        """Preprocess specifically for LBP feature extraction"""
        img = self.preprocess_pipeline(image)
        gray = self.convert_to_grayscale(img)
        return gray
    
    def preprocess_for_color(self, image):
        """Preprocess specifically for color histogram"""
        img = self.preprocess_pipeline(image)
        return img
    
    def visualize_preprocessing(self, image, save_path=None):
        """Visualize preprocessing steps"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        # Resized
        resized = self.resize_image(image)
        axes[0, 1].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('Resized')
        axes[0, 1].axis('off')
        
        # Denoised
        denoised = self.apply_gaussian_blur(resized)
        axes[0, 2].imshow(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
        axes[0, 2].set_title('Denoised')
        axes[0, 2].axis('off')
        
        # Contrast Enhanced
        enhanced = self.enhance_contrast(denoised)
        axes[1, 0].imshow(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title('Contrast Enhanced')
        axes[1, 0].axis('off')
        
        # Grayscale
        gray = self.convert_to_grayscale(enhanced)
        axes[1, 1].imshow(gray, cmap='gray')
        axes[1, 1].set_title('Grayscale')
        axes[1, 1].axis('off')
        
        # HSV
        hsv = self.convert_to_hsv(enhanced)
        axes[1, 2].imshow(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        axes[1, 2].set_title('HSV')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()


def test_preprocessing():
    """Test preprocessing functions"""
    print("Testing Image Preprocessing...")
    
    # Create a sample image for testing
    sample_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    preprocessor = ImagePreprocessor()
    
    # Test individual functions
    resized = preprocessor.resize_image(sample_image)
    print(f"Original size: {sample_image.shape}, Resized: {resized.shape}")
    
    gray = preprocessor.convert_to_grayscale(sample_image)
    print(f"Grayscale shape: {gray.shape}")
    
    preprocessed = preprocessor.preprocess_pipeline(sample_image)
    print(f"Preprocessed shape: {preprocessed.shape}")
    
    print("Preprocessing tests completed successfully!")


if __name__ == "__main__":
    test_preprocessing()
