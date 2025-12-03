# Project Documentation

## Introduction

This project implements a **Pet Breed and Mood Detection System** using classical machine learning techniques without deep learning or CNNs. It demonstrates how traditional computer vision methods combined with ML algorithms can effectively solve image classification problems.

## Technical Architecture

### 1. Image Preprocessing Pipeline

```
Input Image
    ↓
Resize (256×256)
    ↓
Color Space Conversion (RGB/HSV/Grayscale)
    ↓
Noise Reduction (Gaussian/Median Filter)
    ↓
Contrast Enhancement (CLAHE)
    ↓
Face Detection & Cropping (Optional)
    ↓
Feature Extraction
```

### 2. Feature Extraction Methods

#### HOG (Histogram of Oriented Gradients)
- **Purpose**: Captures shape and edge information
- **Parameters**:
  - Orientations: 9
  - Pixels per cell: (8, 8)
  - Cells per block: (2, 2)
  - Block normalization: L2-Hys
- **Output**: ~3780 dimensional feature vector

#### LBP (Local Binary Pattern)
- **Purpose**: Captures texture patterns (fur texture)
- **Parameters**:
  - Points: 24
  - Radius: 3
  - Method: uniform
- **Output**: Histogram of LBP codes

#### Color Histograms
- **Purpose**: Captures color distribution
- **RGB Histogram**: 32 bins per channel = 96 features
- **HSV Histogram**: (8, 8, 8) = 512 features
- **Use Case**: Distinguishing breeds by fur color

#### Haar Cascade Features
- **Purpose**: Face and eye detection
- **Features**:
  - Face width/height ratios
  - Face position
  - Eye count and position
  - Eye distance
- **Output**: 10 dimensional feature vector

#### Edge Features
- **Purpose**: Edge density and distribution
- **Method**: Canny edge detection
- **Output**: Statistical features (mean, std, density)

### 3. Machine Learning Models

#### Breed Classification

**Model Options:**
1. **SVM (Recommended)**
   - Kernel: RBF
   - C: [0.1, 1, 10, 100]
   - Gamma: ['scale', 'auto', 0.001, 0.01]
   - Expected Accuracy: 85-90%

2. **Random Forest**
   - n_estimators: 100
   - max_depth: 20
   - Expected Accuracy: 80-85%

3. **KNN**
   - n_neighbors: 5
   - weights: 'distance'
   - Expected Accuracy: 75-80%

#### Mood Classification

**Model Options:**
1. **SVM (Recommended)**
   - Kernel: RBF
   - C: 10
   - Probability: True
   - Expected Accuracy: 80-85%

2. **Decision Tree**
   - max_depth: 15
   - Expected Accuracy: 70-75%

3. **Naive Bayes**
   - GaussianNB
   - Expected Accuracy: 65-70%

4. **Random Forest**
   - n_estimators: 100
   - Expected Accuracy: 75-80%

### 4. Training Pipeline

```python
# Pseudo-code for training pipeline

# 1. Load and preprocess images
for each image in dataset:
    image = load_image()
    image = preprocess(image)
    features = extract_features(image)
    X.append(features)
    y.append(label)

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y)

# 3. Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Train model
model = SVM()
model.fit(X_train, y_train)

# 5. Evaluate
accuracy = model.score(X_test, y_test)
```

## Dataset Information

### Oxford-IIIT Pet Dataset

- **Source**: https://www.robots.ox.ac.uk/~vgg/data/pets/
- **Total Images**: ~7,000
- **Species**: 37 pet breeds (dogs and cats)
- **Our Subset**: 10 breeds
  - 7 Dog breeds
  - 3 Cat breeds

### Selected Breeds

**Dogs:**
1. Labrador Retriever
2. German Shepherd
3. Golden Retriever
4. Pug
5. Beagle
6. Siberian Husky
7. Bulldog

**Cats:**
8. Persian Cat
9. Siamese Cat
10. Bengal Cat

### Mood Dataset

**Note**: Mood-labeled dataset needs manual collection or use of specialized datasets.

**Mood Classes:**
1. **Happy**: Relaxed posture, open mouth, tail up
2. **Sad**: Drooping ears, closed eyes, low energy
3. **Angry/Aggressive**: Raised hackles, bared teeth, alert stance
4. **Relaxed/Neutral**: Calm expression, normal posture

## Performance Metrics

### Evaluation Metrics

1. **Accuracy**: Overall correct predictions
2. **Precision**: Correct positive predictions / Total positive predictions
3. **Recall**: Correct positive predictions / Total actual positives
4. **F1-Score**: Harmonic mean of precision and recall
5. **Confusion Matrix**: Visual representation of predictions

### Expected Performance

**Breed Classification:**
- Training Accuracy: 90-95%
- Test Accuracy: 80-90%
- Inference Time: <0.5 seconds per image

**Mood Classification:**
- Training Accuracy: 85-90%
- Test Accuracy: 75-85%
- Inference Time: <0.5 seconds per image

## API Reference

### ImagePreprocessor

```python
class ImagePreprocessor:
    def resize_image(image) -> np.ndarray
    def convert_to_grayscale(image) -> np.ndarray
    def apply_gaussian_blur(image) -> np.ndarray
    def enhance_contrast(image) -> np.ndarray
    def detect_and_crop_face(image) -> np.ndarray
    def preprocess_pipeline(image) -> np.ndarray
```

### FeatureExtractor

```python
class FeatureExtractor:
    def extract_hog_features(image) -> np.ndarray
    def extract_lbp_features(image) -> np.ndarray
    def extract_color_histogram(image) -> np.ndarray
    def extract_hsv_histogram(image) -> np.ndarray
    def detect_haar_features(image) -> np.ndarray
    def extract_combined_features(image) -> np.ndarray
```

### PetPredictor

```python
class PetPredictor:
    def predict(image) -> dict:
        # Returns:
        {
            'breed': str,
            'breed_confidence': float,
            'mood': str,
            'mood_confidence': float,
            'error': str or None
        }
```

## Deployment

### Streamlit Cloud

1. Push code to GitHub
2. Connect to Streamlit Cloud
3. Deploy automatically

### Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

### Heroku

```bash
# Install Heroku CLI
heroku create your-app-name
git push heroku main
```

## Future Enhancements

1. **Audio Analysis**: Detect mood from bark/meow sounds
2. **Video Analysis**: Real-time detection in video streams
3. **Health Monitoring**: Detect signs of illness
4. **Multi-pet Detection**: Identify multiple pets in one image
5. **Mobile App**: Native iOS/Android application
6. **IoT Integration**: Smart pet monitoring devices
7. **Cloud Storage**: Store and analyze pet behavior over time
8. **Social Features**: Share and compare with other pet owners

## References

1. Parkhi, O. M., et al. "Cats and dogs." IEEE CVPR, 2012.
2. Dalal, N., Triggs, B. "Histograms of oriented gradients for human detection." IEEE CVPR, 2005.
3. Ojala, T., et al. "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns." IEEE TPAMI, 2002.
4. Viola, P., Jones, M. "Rapid object detection using a boosted cascade of simple features." IEEE CVPR, 2001.

## License

Educational Project - Department of Electronics and Telecommunication Engineering

## Contact

For questions or contributions, please contact the team members.
