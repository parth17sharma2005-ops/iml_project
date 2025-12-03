"""
Feature Extraction Module
Implements HOG, LBP, Color Histogram, and Haar Cascade features
"""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage import exposure
import matplotlib.pyplot as plt


class FeatureExtractor:
    """Class for extracting various features from images"""
    
    def __init__(self):
        self.hog_params = {
            'orientations': 9,
            'pixels_per_cell': (8, 8),
            'cells_per_block': (2, 2),
            'block_norm': 'L2-Hys'
        }
        
        self.lbp_params = {
            'n_points': 24,
            'radius': 3,
            'method': 'uniform'
        }
    
    def extract_hog_features(self, image):
        """
        Extract HOG (Histogram of Oriented Gradients) features
        Best for shape and edge detection
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Extract HOG features
        features = hog(
            gray,
            orientations=self.hog_params['orientations'],
            pixels_per_cell=self.hog_params['pixels_per_cell'],
            cells_per_block=self.hog_params['cells_per_block'],
            block_norm=self.hog_params['block_norm'],
            visualize=False,
            feature_vector=True
        )
        
        return features
    
    def extract_hog_with_visualization(self, image):
        """Extract HOG features with visualization"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        features, hog_image = hog(
            gray,
            orientations=self.hog_params['orientations'],
            pixels_per_cell=self.hog_params['pixels_per_cell'],
            cells_per_block=self.hog_params['cells_per_block'],
            block_norm=self.hog_params['block_norm'],
            visualize=True,
            feature_vector=True
        )
        
        # Rescale histogram for better visualization
        hog_image = exposure.rescale_intensity(hog_image, in_range=(0, 10))
        
        return features, hog_image
    
    def extract_lbp_features(self, image):
        """
        Extract LBP (Local Binary Pattern) features
        Best for texture analysis
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Compute LBP
        lbp = local_binary_pattern(
            gray,
            self.lbp_params['n_points'],
            self.lbp_params['radius'],
            method=self.lbp_params['method']
        )
        
        # Create histogram of LBP
        n_bins = int(lbp.max() + 1)
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        
        return hist
    
    def extract_color_histogram(self, image, bins=32):
        """
        Extract color histogram features
        Best for color-based classification
        """
        if len(image.shape) == 2:
            # Grayscale image
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist
        
        # Color image - compute histogram for each channel
        histograms = []
        for i in range(3):
            hist = cv2.calcHist([image], [i], None, [bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            histograms.append(hist)
        
        # Concatenate all channel histograms
        return np.concatenate(histograms)
    
    def extract_hsv_histogram(self, image, bins=(8, 8, 8)):
        """
        Extract histogram from HSV color space
        Better for color-based features
        """
        if len(image.shape) == 2:
            return self.extract_color_histogram(image)
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Compute 3D histogram
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None, list(bins),
            [0, 180, 0, 256, 0, 256]
        )
        
        # Normalize and flatten
        hist = cv2.normalize(hist, hist).flatten()
        
        return hist
    
    def detect_haar_features(self, image):
        """
        Detect face and eyes using Haar Cascades
        Returns features based on detection
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Load cascades
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Detect faces and eyes
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Create feature vector
        features = np.zeros(10)
        
        if len(faces) > 0:
            # Face features
            x, y, w, h = faces[0]
            features[0] = w / gray.shape[1]  # Face width ratio
            features[1] = h / gray.shape[0]  # Face height ratio
            features[2] = w / h  # Face aspect ratio
            features[3] = (x + w/2) / gray.shape[1]  # Face center x
            features[4] = (y + h/2) / gray.shape[0]  # Face center y
            features[5] = len(faces)  # Number of faces
        
        if len(eyes) > 0:
            features[6] = len(eyes)  # Number of eyes
            # Average eye position
            eye_centers = [(x + w/2, y + h/2) for x, y, w, h in eyes]
            if len(eye_centers) >= 2:
                # Distance between eyes (normalized)
                dist = np.linalg.norm(
                    np.array(eye_centers[0]) - np.array(eye_centers[1])
                )
                features[7] = dist / max(gray.shape)
        
        return features
    
    def extract_edge_features(self, image):
        """Extract edge-based features using Canny"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Calculate edge statistics
        features = np.array([
            np.mean(edges),
            np.std(edges),
            np.sum(edges > 0) / edges.size,  # Edge density
        ])
        
        return features
    
    def extract_combined_features(self, image):
        """
        Extract all features and combine them
        This creates a comprehensive feature vector
        """
        features = []
        
        # HOG features
        hog_feat = self.extract_hog_features(image)
        features.append(hog_feat)
        
        # LBP features
        lbp_feat = self.extract_lbp_features(image)
        features.append(lbp_feat)
        
        # Color histogram
        color_hist = self.extract_color_histogram(image, bins=32)
        features.append(color_hist)
        
        # HSV histogram
        hsv_hist = self.extract_hsv_histogram(image, bins=(8, 8, 8))
        features.append(hsv_hist)
        
        # Haar features
        haar_feat = self.detect_haar_features(image)
        features.append(haar_feat)
        
        # Edge features
        edge_feat = self.extract_edge_features(image)
        features.append(edge_feat)
        
        # Concatenate all features
        combined = np.concatenate(features)
        
        return combined
    
    def visualize_features(self, image, save_path=None):
        """Visualize different feature extraction methods"""
        fig = plt.figure(figsize=(15, 10))
        
        # Original image
        ax1 = plt.subplot(2, 3, 1)
        if len(image.shape) == 3:
            ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax1.imshow(image, cmap='gray')
        ax1.set_title('Original Image')
        ax1.axis('off')
        
        # HOG visualization
        ax2 = plt.subplot(2, 3, 2)
        _, hog_image = self.extract_hog_with_visualization(image)
        ax2.imshow(hog_image, cmap='gray')
        ax2.set_title('HOG Features')
        ax2.axis('off')
        
        # LBP visualization
        ax3 = plt.subplot(2, 3, 3)
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        lbp = local_binary_pattern(gray, self.lbp_params['n_points'],
                                   self.lbp_params['radius'],
                                   method=self.lbp_params['method'])
        ax3.imshow(lbp, cmap='gray')
        ax3.set_title('LBP Features')
        ax3.axis('off')
        
        # Color histogram
        ax4 = plt.subplot(2, 3, 4)
        if len(image.shape) == 3:
            colors = ('b', 'g', 'r')
            for i, color in enumerate(colors):
                hist = cv2.calcHist([image], [i], None, [256], [0, 256])
                ax4.plot(hist, color=color)
        else:
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            ax4.plot(hist)
        ax4.set_title('Color Histogram')
        ax4.set_xlabel('Pixel Value')
        ax4.set_ylabel('Frequency')
        
        # Edge detection
        ax5 = plt.subplot(2, 3, 5)
        edges = cv2.Canny(gray, 50, 150)
        ax5.imshow(edges, cmap='gray')
        ax5.set_title('Edge Detection')
        ax5.axis('off')
        
        # Haar cascade detection
        ax6 = plt.subplot(2, 3, 6)
        img_copy = image.copy()
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
        if len(image.shape) == 3:
            ax6.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
        else:
            ax6.imshow(img_copy, cmap='gray')
        ax6.set_title('Face Detection')
        ax6.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Feature visualization saved to {save_path}")
        
        plt.show()


def test_feature_extraction():
    """Test feature extraction functions"""
    print("Testing Feature Extraction...")
    
    # Create a sample image
    sample_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    extractor = FeatureExtractor()
    
    # Test individual feature extraction
    hog_features = extractor.extract_hog_features(sample_image)
    print(f"HOG features shape: {hog_features.shape}")
    
    lbp_features = extractor.extract_lbp_features(sample_image)
    print(f"LBP features shape: {lbp_features.shape}")
    
    color_hist = extractor.extract_color_histogram(sample_image)
    print(f"Color histogram shape: {color_hist.shape}")
    
    combined = extractor.extract_combined_features(sample_image)
    print(f"Combined features shape: {combined.shape}")
    
    print("Feature extraction tests completed successfully!")


if __name__ == "__main__":
    test_feature_extraction()
