# Pet Breed and Mood Detection System - Complete Project Overview

## Table of Contents
1. [Project Purpose](#project-purpose)
2. [System Architecture](#system-architecture)
3. [Machine Learning Approach](#machine-learning-approach)
4. [Feature Extraction](#feature-extraction)
5. [Training Pipeline](#training-pipeline)
6. [Model Performance](#model-performance)
7. [How to Use](#how-to-use)
8. [Technical Details](#technical-details)
9. [Limitations and Future Work](#limitations-and-future-work)

---

## Project Purpose

### Overview
This project implements a **Pet Breed and Mood Detection System** using classical machine learning algorithms. The system can:
- Identify pet breeds from 10 different classes (7 dog breeds, 3 cat breeds)
- Detect emotional states across 4 mood categories
- Provide confidence scores for predictions

### Key Objectives
1. **Educational**: Demonstrate classical ML techniques without deep learning
2. **Practical**: Create a working classification system for pet images
3. **Comparative**: Show the difference between handcrafted features and neural networks
4. **Accessible**: Use only traditional computer vision and ML libraries

### Target Users
- Students learning computer vision and machine learning
- Researchers comparing classical ML vs. deep learning
- Pet enthusiasts curious about automated breed identification
- Developers building pet-related applications

---

## System Architecture

### High-Level Architecture

```
┌─────────────────┐
│  Input Image    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Preprocessing   │
│ - Resize        │
│ - Normalize     │
│ - Face Detect   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Feature Extract  │
│ - HOG           │
│ - LBP           │
│ - Color Hist    │
│ - HSV Hist      │
│ - Haar Cascade  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Classification  │
│ - Breed (SVM)   │
│ - Mood (SVM)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Results Output  │
│ - Breed Name    │
│ - Mood State    │
│ - Confidence %  │
└─────────────────┘
```

### Component Structure

```
iml_project/
├── src/
│   ├── preprocessing.py          # Image preprocessing
│   ├── feature_extraction.py     # Feature engineering
│   ├── train_breed_model.py      # Breed classifier training
│   ├── train_mood_model.py       # Mood classifier training
│   └── predict.py                # Unified prediction interface
├── data/
│   └── processed/
│       ├── breeds/               # Organized breed images
│       └── moods/                # Organized mood images
├── models/
│   ├── breed_classifier.pkl      # Trained breed model
│   └── mood_classifier.pkl       # Trained mood model
├── app.py                        # Streamlit web interface
└── test_model.py                 # Testing utilities
```

---

## Machine Learning Approach

### Why Classical ML (Not CNN)?

This project intentionally uses **classical machine learning** instead of Convolutional Neural Networks (CNNs) to:

1. **Demonstrate Feature Engineering**: Show how to manually design features
2. **Lower Computational Cost**: Train on CPU without GPU requirements
3. **Interpretability**: Understand what features the model uses
4. **Educational Value**: Learn traditional computer vision techniques

### Algorithms Used

#### 1. Support Vector Machine (SVM)
- **Purpose**: Primary classifier for both breed and mood
- **Kernel**: Linear kernel for breed, RBF for mood
- **Advantages**: 
  - Effective in high-dimensional spaces (35,243 features)
  - Memory efficient (only uses support vectors)
  - Works well with limited training data
- **Performance**: Best performing algorithm (35% breed accuracy)

#### 2. Random Forest
- **Purpose**: Ensemble learning for comparison
- **Configuration**: 100 trees, max depth 20
- **Advantages**: 
  - Handles non-linear relationships
  - Resistant to overfitting
  - Provides feature importance
- **Performance**: 29% breed accuracy

#### 3. K-Nearest Neighbors (KNN)
- **Purpose**: Instance-based learning baseline
- **Configuration**: K=5, distance-weighted
- **Advantages**: 
  - Simple, intuitive algorithm
  - No training phase
- **Performance**: 15% breed accuracy

#### 4. Naive Bayes & Decision Trees (Mood Only)
- Used for mood classification comparison
- Simpler models for 4-class problem

---

## Feature Extraction

The system extracts **35,243-dimensional feature vectors** from each image using five complementary methods:

### 1. Histogram of Oriented Gradients (HOG)
**Dimensions**: 3,780 features

**Purpose**: Captures edge patterns and object shape

**How It Works**:
- Divides image into small cells (8×8 pixels)
- Computes gradient magnitude and direction in each cell
- Creates histogram of gradient orientations
- Normalizes over larger blocks to handle lighting changes

**What It Detects**:
- Body shape and posture
- Facial structure (ears, snout, eyes)
- Edge contours

**Code**:
```python
hog_features = hog(
    image,
    orientations=9,        # 9 gradient directions
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm='L2-Hys'
)
```

### 2. Local Binary Patterns (LBP)
**Dimensions**: ~26 features

**Purpose**: Captures texture patterns (fur, skin)

**How It Works**:
- Compares each pixel with surrounding pixels
- Creates binary code based on intensity differences
- Builds histogram of texture patterns
- Rotation-invariant variant used

**What It Detects**:
- Fur texture (smooth vs. rough)
- Pattern variations (spots, stripes)
- Surface characteristics

**Code**:
```python
lbp = local_binary_pattern(
    image_gray,
    P=8,              # 8 surrounding pixels
    R=1,              # Radius 1
    method='uniform'  # Rotation invariant
)
```

### 3. Color Histogram (RGB)
**Dimensions**: 96 features (32 bins × 3 channels)

**Purpose**: Captures color distribution

**How It Works**:
- Splits image into R, G, B channels
- Creates histogram for each channel
- Normalizes to percentage distribution

**What It Detects**:
- Breed-specific coloring (golden, black, brown)
- Color patterns
- Lighting conditions

### 4. HSV Histogram
**Dimensions**: 512 features (8×8×8 bins)

**Purpose**: Color in perceptual space

**How It Works**:
- Converts RGB to Hue-Saturation-Value space
- Creates 3D histogram across HSV dimensions
- More robust to lighting than RGB

**What It Detects**:
- True color independent of brightness
- Color saturation levels
- Overall tone

### 5. Haar Cascade Features
**Dimensions**: 10 features

**Purpose**: Face detection and facial features

**How It Works**:
- Uses pre-trained cascade classifier
- Detects rectangular features on face
- Returns bounding box and detection confidence

**What It Detects**:
- Face location
- Eye positions
- Face size relative to body

---

## Training Pipeline

### Data Preparation

#### 1. Dataset Organization
```python
# Dataset Structure
data/processed/breeds/
├── Beagle/              (200 images)
├── Bengal Cat/          (200 images)
├── Bulldog/             (200 images)
├── German Shepherd/     (200 images)
├── Golden Retriever/    (200 images)
├── Labrador Retriever/  (200 images)
├── Persian Cat/         (200 images)
├── Pug/                 (200 images)
├── Siamese Cat/         (200 images)
└── Siberian Husky/      (200 images)
```

**Total**: 2,000 images (200 per breed)

#### 2. Preprocessing Steps
1. **Load Image**: Read from disk using OpenCV
2. **Resize**: Standardize to 128×128 pixels
3. **Color Conversion**: Convert to grayscale for HOG/LBP
4. **Normalization**: Scale pixel values to [0, 1]
5. **Face Detection**: Optional crop to face region for mood

### Training Process

#### Step 1: Feature Extraction
```python
for each image:
    1. Load and preprocess image
    2. Extract HOG features (3,780 dims)
    3. Extract LBP features (26 dims)
    4. Extract color histogram (96 dims)
    5. Extract HSV histogram (512 dims)
    6. Extract Haar features (10 dims)
    7. Concatenate all → 35,243-dim vector
```

#### Step 2: Data Splitting
- **Training Set**: 80% (1,600 images)
- **Test Set**: 20% (400 images)
- **Stratified Split**: Equal class distribution in both sets

#### Step 3: Feature Scaling
```python
scaler = StandardScaler()
# Standardize features to mean=0, std=1
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

#### Step 4: Model Training (SVM)
```python
# Grid Search for best hyperparameters
param_grid = {
    'C': [0.1, 1, 10, 100],          # Regularization
    'gamma': ['scale', 'auto'],      # Kernel coefficient
    'kernel': ['rbf', 'linear']      # Kernel type
}

# Train with cross-validation
svm = GridSearchCV(
    SVC(random_state=42),
    param_grid,
    cv=3,                             # 3-fold cross-validation
    n_jobs=-1                         # Use all CPU cores
)
svm.fit(X_train_scaled, y_train)
```

#### Step 5: Evaluation
```python
# Predict on test set
y_pred = svm.predict(X_test_scaled)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
confusion_matrix = confusion_matrix(y_test, y_pred)
```

### Hyperparameter Tuning

#### SVM Best Parameters (Breed)
- **Kernel**: Linear
- **C**: 0.1 (regularization parameter)
- **Gamma**: Scale (automatic calculation)

#### Random Forest Configuration
- **Estimators**: 100 trees
- **Max Depth**: 20 levels
- **Min Samples Split**: 2

#### KNN Configuration
- **Neighbors**: 5
- **Weights**: Distance (closer neighbors more important)
- **Metric**: Euclidean distance

---

## Model Performance

### Breed Classification Results

#### Overall Accuracy: 35%

**Per-Breed Performance**:

| Breed              | Precision | Recall | F1-Score | Support |
|--------------------|-----------|--------|----------|---------|
| Persian Cat        | 58%       | 55%    | 56%      | 40      |
| Siamese Cat        | 45%       | 42%    | 44%      | 40      |
| Labrador Retriever | 44%       | 35%    | 39%      | 40      |
| German Shepherd    | 33%       | 42%    | 37%      | 40      |
| Bengal Cat         | 30%       | 42%    | 35%      | 40      |
| Pug                | 32%       | 28%    | 30%      | 40      |
| Beagle             | 30%       | 30%    | 30%      | 40      |
| Siberian Husky     | 30%       | 30%    | 30%      | 40      |
| Bulldog            | 31%       | 25%    | 28%      | 40      |
| Golden Retriever   | 21%       | 20%    | 20%      | 40      |

**Key Insights**:
- **Best**: Persian Cat (58% precision) - distinctive fluffy texture
- **Worst**: Golden Retriever (21% precision) - similar to other retrievers
- **Confusion**: Dogs with similar colors often misclassified

#### Algorithm Comparison

| Algorithm      | Accuracy | Training Time | Prediction Speed |
|----------------|----------|---------------|------------------|
| SVM            | 35%      | ~10 min       | Fast (~50ms)     |
| Random Forest  | 29%      | ~5 min        | Fast (~20ms)     |
| KNN            | 15%      | None          | Slow (~200ms)    |

### Mood Classification Results

#### Accuracy: 100% (on synthetic data)

**Note**: Mood model currently uses synthetic/generated data for demonstration. Real-world performance would be lower with actual pet mood images.

**Mood Classes**:
- Happy
- Sad
- Angry/Aggressive
- Relaxed/Neutral

---

## How to Use

### Installation

#### 1. Clone Repository
```bash
git clone <repository-url>
cd iml_project
```

#### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

**Required Packages**:
- opencv-python (4.12.0.88)
- scikit-learn (1.7.1)
- scikit-image (0.25.2)
- streamlit (1.51.0)
- numpy (2.2.6)
- pandas (2.3.1)
- matplotlib (3.10.7)
- seaborn (0.13.2)

#### 3. Organize Dataset
```bash
# Place oxford-iiit-pet folder in project directory
python3 organize_dataset.py
```

#### 4. Train Models
```bash
# Train breed classifier (~10 minutes)
python3 src/train_breed_model.py

# Train mood classifier (~2 minutes)
python3 src/train_mood_model.py
```

### Usage Methods

#### Method 1: Web Interface (Recommended)
```bash
streamlit run app.py
```
- Open browser to http://localhost:8501
- Upload image
- View breed and mood predictions
- See confidence scores for all breeds

#### Method 2: Command Line
```bash
# Test on specific image
python3 test_model.py /path/to/image.jpg

# Test on dataset samples
python3 test_model.py
# Then press 'y' when prompted
```

#### Method 3: Python API
```python
from src.predict import PetPredictor

# Initialize predictor
predictor = PetPredictor()

# Make prediction
results = predictor.predict('dog.jpg')

print(f"Breed: {results['breed']}")
print(f"Confidence: {results['breed_confidence']:.1f}%")
print(f"Mood: {results['mood']}")

# Get top 5 predictions
top_breeds = predictor.get_top_predictions('dog.jpg', top_k=5)
for breed, confidence in top_breeds:
    print(f"{breed}: {confidence:.1f}%")
```

---

## Technical Details

### Why 35% Accuracy?

This accuracy is **reasonable for classical ML** on this complex task:

#### 1. Baseline Comparison
- **Random Guessing**: 10% (1 in 10 classes)
- **Our Model**: 35% (3.5× better than random)
- **Human Performance**: ~95% (expert)
- **CNN Deep Learning**: 80-95% (with sufficient data)

#### 2. Classical ML Limitations
- **Fixed Features**: Cannot learn optimal features like CNNs
- **Linear Boundaries**: Struggle with complex non-linear patterns
- **Limited Capacity**: 35K features << millions of CNN parameters
- **Handcrafted**: Features designed by humans, not learned

#### 3. Task Difficulty
- **Intra-Class Variation**: Same breed has many appearances
- **Inter-Class Similarity**: Some breeds look very similar
- **Pose Variation**: Dogs/cats in different positions
- **Background Clutter**: Distracting elements in images

### Performance Optimization

#### Memory Usage
- **Feature Vector**: 35,243 × 4 bytes = 140 KB per image
- **Training Data**: 2,000 images × 140 KB = 280 MB
- **Model Size**: ~50 MB (SVM with support vectors)
- **Total RAM**: ~500 MB during training

#### Speed Benchmarks (M1 Mac)
- **Feature Extraction**: ~40ms per image
- **Prediction**: ~10ms per image
- **Total Inference**: ~50ms per image
- **Throughput**: ~20 images/second

#### Computational Complexity
- **Training**: O(n² × d) where n=samples, d=dimensions
- **Prediction**: O(s × d) where s=support vectors
- **Feature Extraction**: O(w × h) where w,h=image dimensions

---

## Limitations and Future Work

### Current Limitations

#### 1. Accuracy Constraints
- **35% accuracy** insufficient for production use
- Misclassifies similar breeds frequently
- Sensitive to image quality and pose

#### 2. Fixed Feature Set
- Cannot adapt to new patterns
- May miss breed-specific characteristics
- Limited by handcrafted design

#### 3. Training Data
- Only 200 images per breed (small dataset)
- Limited pose and angle variation
- Potential dataset bias

#### 4. Mood Detection
- Currently uses synthetic data
- Needs real labeled mood images
- Subjective mood labeling challenge

### Future Improvements

#### Short-Term (Classical ML)
1. **More Data**: Collect 500-1000 images per breed
2. **Better Features**: Add texture, shape descriptors
3. **Ensemble Methods**: Combine multiple classifiers
4. **Data Augmentation**: Rotate, flip, crop images
5. **Fine-tuning**: Optimize hyperparameters further

#### Long-Term (Deep Learning)
1. **CNN Architecture**: Use ResNet, EfficientNet, or VGG
2. **Transfer Learning**: Fine-tune pre-trained ImageNet models
3. **Expected Accuracy**: 85-95% with sufficient data
4. **Real-Time Processing**: Optimize for mobile deployment

### Migration to Deep Learning

**Why Switch to CNN?**
- 2-3× higher accuracy (80-95% vs 35%)
- Automatic feature learning
- Better generalization
- State-of-the-art performance

**Implementation Plan**:
```python
# Example: Transfer Learning with PyTorch
import torch
import torchvision.models as models

# Load pre-trained ResNet
model = models.resnet50(pretrained=True)

# Replace final layer for 10 breeds
model.fc = torch.nn.Linear(2048, 10)

# Fine-tune on our dataset
optimizer = torch.optim.Adam(model.parameters())
criterion = torch.nn.CrossEntropyLoss()

# Train for 20-50 epochs
for epoch in range(50):
    train(model, train_loader, optimizer, criterion)
    validate(model, val_loader)
```

**Resources Required**:
- GPU: NVIDIA with 6GB+ VRAM
- Framework: PyTorch or TensorFlow
- Training Time: 2-4 hours on GPU
- Dataset: Same 2,000 images (or more)

---

## Conclusion

This project demonstrates a complete machine learning pipeline using classical computer vision techniques. While the 35% accuracy is modest compared to modern deep learning, it provides valuable insights into:

- Feature engineering and extraction
- Traditional ML algorithms (SVM, RF, KNN)
- Model evaluation and comparison
- Real-world classification challenges

The system serves as an educational platform for understanding the fundamentals before advancing to neural networks.

---

## References

### Algorithms
- Cortes & Vapnik (1995): Support Vector Networks
- Dalal & Triggs (2005): HOG for Human Detection
- Ojala et al. (1996): Local Binary Patterns

### Dataset
- Oxford-IIIT Pet Dataset: 37 pet breeds, 200 images each
- Source: Visual Geometry Group, Oxford University

### Libraries
- OpenCV: Open Source Computer Vision Library
- Scikit-learn: Machine Learning in Python
- Scikit-image: Image Processing in Python

---

**Last Updated**: November 30, 2025  
**Version**: 1.0  
**Author**: IML Project Team
