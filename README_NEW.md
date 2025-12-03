# Pet Breed and Mood Detection System

> A comprehensive machine learning system for classifying pet breeds and detecting emotional states using classical computer vision and ML algorithms.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12-green.svg)](https://opencv.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.51-red.svg)](https://streamlit.io/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [Performance](#performance)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Usage Examples](#usage-examples)
- [Development](#development)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Team](#team)
- [License](#license)

---

## 🎯 Overview

This project implements a complete machine learning pipeline using **classical ML algorithms** (not deep learning) to demonstrate traditional computer vision techniques. The system achieves **35% accuracy** on breed classification across 10 classes using handcrafted features and Support Vector Machines.

### Purpose

- **Educational**: Demonstrate classical ML techniques and feature engineering
- **Practical**: Create a working classification system for pet images
- **Comparative**: Show differences between handcrafted features and neural networks
- **Accessible**: Use traditional CV/ML libraries without GPU requirements

### Key Capabilities

- ✅ Identifies **10 pet breeds** (7 dogs, 3 cats)
- ✅ Detects **4 emotional states**
- ✅ Extracts **35,243-dimensional feature vectors**
- ✅ Compares **5 ML algorithms**
- ✅ Provides **professional web interface**
- ✅ Includes **comprehensive documentation**

---

## ✨ Features

### Machine Learning
- **Algorithms**: SVM, Random Forest, KNN, Decision Trees, Naive Bayes
- **Feature Engineering**: 35,243 features combining HOG, LBP, Color, HSV, Haar
- **Hyperparameter Tuning**: GridSearchCV with cross-validation
- **Model Evaluation**: Accuracy, precision, recall, F1-score, confusion matrices

### Image Processing
- **Preprocessing**: Resize, normalize, grayscale conversion
- **Face Detection**: Haar cascade for mood analysis
- **Feature Extraction**: Multiple complementary methods
- **Optimization**: ~50ms inference time per image

### User Interface
- **Professional Dashboard**: Minimalist Streamlit web app
- **Command-Line Tools**: Python scripts for batch processing
- **API Interface**: Direct Python integration
- **Visualization**: Real-time confidence scores and predictions

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone <repository-url>
cd iml_project

# Install dependencies
pip install -r requirements.txt
```

### Dataset Setup

```bash
# If you have the Oxford-IIIT Pet dataset folder
python3 organize_dataset.py
```

### Training Models

```bash
# Train breed classifier (~10 minutes)
python3 src/train_breed_model.py

# Train mood classifier (~2 minutes)
python3 src/train_mood_model.py
```

### Run Application

```bash
# Launch professional web interface
streamlit run app_professional.py

# Or use command-line testing
python3 test_model.py /path/to/image.jpg
```

---

## 📚 Documentation

### Complete Guides

- **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)** - Complete technical documentation
  - System architecture and design
  - ML algorithms explained in detail
  - Feature extraction methodology
  - Training pipeline walkthrough
  - Performance analysis
  - Limitations and future improvements

- **[DOCUMENTATION.md](DOCUMENTATION.md)** - API reference and advanced usage

- **[QUICKSTART.md](QUICKSTART.md)** - Step-by-step beginner guide

### Quick Links

- [How Feature Extraction Works](#) → See PROJECT_OVERVIEW.md
- [Why 35% Accuracy?](#) → See PROJECT_OVERVIEW.md
- [Improving the Model](#) → See PROJECT_OVERVIEW.md
- [Migrating to Deep Learning](#) → See PROJECT_OVERVIEW.md

---

## 📊 Performance

### Breed Classification Results

| Metric | Value |
|--------|-------|
| **Algorithm** | Support Vector Machine (Linear) |
| **Overall Accuracy** | 35% |
| **Training Data** | 2,000 images (200 per breed) |
| **Feature Dimensions** | 35,243 |
| **Inference Speed** | ~50ms per image |
| **Model Size** | ~50 MB |

### Per-Breed Performance

| Breed | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Persian Cat ⭐ | 58% | 55% | 56% |
| Siamese Cat | 45% | 42% | 44% |
| Labrador Retriever | 44% | 35% | 39% |
| German Shepherd | 33% | 42% | 37% |
| Bengal Cat | 30% | 42% | 35% |
| Pug | 32% | 28% | 30% |
| Beagle | 30% | 30% | 30% |
| Siberian Husky | 30% | 30% | 30% |
| Bulldog | 31% | 25% | 28% |
| Golden Retriever | 21% | 20% | 20% |

### Algorithm Comparison

| Algorithm | Accuracy | Training Time | Inference Speed |
|-----------|----------|---------------|-----------------|
| **SVM** | **35%** | ~10 min | Fast (~50ms) |
| Random Forest | 29% | ~5 min | Fast (~20ms) |
| KNN | 15% | None | Slow (~200ms) |

### Why 35% Accuracy?

This is **reasonable for classical ML**:
- **Random Baseline**: 10% (1 in 10 classes)
- **Our Model**: 35% (3.5× better than random)
- **CNN Deep Learning**: 80-95% (for comparison)

The lower accuracy demonstrates the limitations of handcrafted features vs. learned neural network representations.

---

## 🛠 Technology Stack

### Core Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| **OpenCV** | 4.12.0 | Image processing, face detection |
| **Scikit-learn** | 1.7.1 | ML algorithms, evaluation metrics |
| **Scikit-image** | 0.25.2 | Advanced image processing, HOG, LBP |
| **NumPy** | 2.2.6 | Numerical computations |
| **Pandas** | 2.3.1 | Data manipulation |
| **Streamlit** | 1.51.0 | Web interface |
| **Matplotlib** | 3.10.7 | Visualization |
| **Seaborn** | 0.13.2 | Statistical plots |

### Requirements

- **Python**: 3.8 or higher
- **Platform**: macOS, Linux, Windows
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 1GB for models and dataset

---

## 📁 Project Structure

```
iml_project/
├── src/                           # Source code
│   ├── preprocessing.py           # Image preprocessing pipeline
│   ├── feature_extraction.py      # Feature engineering (35,243 dims)
│   ├── train_breed_model.py       # Breed classifier training
│   ├── train_mood_model.py        # Mood classifier training
│   ├── predict.py                 # Unified prediction interface
│   └── utils.py                   # Helper functions
│
├── data/                          # Dataset
│   └── processed/
│       ├── breeds/                # 10 breed folders (2,000 images)
│       └── moods/                 # 4 mood folders
│
├── models/                        # Trained models
│   ├── breed_classifier.pkl       # SVM breed model
│   ├── mood_classifier.pkl        # SVM mood model
│   └── *_confusion_matrix.png     # Evaluation visualizations
│
├── app_professional.py            # Professional web interface
├── test_model.py                  # Testing and evaluation
├── organize_dataset.py            # Dataset organization utility
│
├── PROJECT_OVERVIEW.md            # Complete technical documentation
├── DOCUMENTATION.md               # API reference
├── QUICKSTART.md                  # Beginner guide
├── README.md                      # This file
└── requirements.txt               # Python dependencies
```

---

## 💻 Usage Examples

### Web Interface

```bash
streamlit run app_professional.py
```

Then open http://localhost:8501 and:
1. Upload a pet image
2. Click "Analyze Image"
3. View breed, mood, and confidence scores

### Command Line

```bash
# Test specific image
python3 test_model.py /path/to/dog.jpg

# Test dataset samples
python3 test_model.py  # Press 'y' when prompted
```

### Python API

```python
from src.predict import PetPredictor

# Initialize predictor
predictor = PetPredictor()

# Single prediction
results = predictor.predict('dog.jpg')
print(f"Breed: {results['breed']} ({results['breed_confidence']:.1f}%)")
print(f"Mood: {results['mood']} ({results['mood_confidence']:.1f}%)")

# Top 5 predictions
top_breeds = predictor.get_top_predictions('dog.jpg', top_k=5)
for breed, confidence in top_breeds:
    print(f"{breed}: {confidence:.1f}%")
```

### Batch Processing

```python
import glob
from src.predict import PetPredictor

predictor = PetPredictor()
images = glob.glob('images/*.jpg')

for img_path in images:
    results = predictor.predict(img_path)
    print(f"{img_path}: {results['breed']}")
```

---

## 🔧 Development

### Running Tests

```bash
# Test on dataset samples
python3 test_model.py

# Test specific image with detailed output
python3 test_model.py path/to/image.jpg
```

### Retraining Models

```bash
# Retrain with full dataset
python3 src/train_breed_model.py

# View training metrics in terminal output
# Check confusion matrices in models/ directory
```

### Viewing Results

- **Confusion Matrices**: `models/breed_confusion_matrix.png`
- **Model Files**: `models/*.pkl`
- **Training Logs**: Terminal output during training

---

## ⚠️ Limitations

### Current Constraints

1. **Accuracy**: 35% overall accuracy limits production deployment
2. **Fixed Features**: Cannot learn optimal features like CNNs
3. **Training Data**: Only 200 images per breed (relatively small)
4. **Similarity Issues**: Struggles with visually similar breeds (Golden vs. Labrador)
5. **Mood Detection**: Currently uses synthetic data (demonstration only)
6. **Computational Cost**: Feature extraction takes ~40ms per image

### Known Issues

- **Similar Breeds**: Golden Retrievers often confused with other retrievers
- **Pose Variation**: Performance degrades with unusual angles
- **Background Clutter**: Busy backgrounds reduce accuracy
- **Lighting**: Poor lighting conditions affect feature quality

---

## 🚀 Future Work

### Short-Term Improvements (Classical ML)

- [ ] Collect 500-1000 images per breed
- [ ] Add SIFT/SURF feature descriptors
- [ ] Implement ensemble methods (voting, stacking)
- [ ] Apply data augmentation (rotation, flip, crop)
- [ ] Fine-tune hyperparameters per breed
- [ ] Collect real mood-labeled images

### Long-Term Migration (Deep Learning)

- [ ] Implement CNN architecture (ResNet50, EfficientNet)
- [ ] Use transfer learning from ImageNet
- [ ] Expected accuracy improvement: 80-95%
- [ ] Real-time processing optimization
- [ ] Mobile deployment (TensorFlow Lite)
- [ ] Multi-modal fusion (image + metadata)

### Example: Switching to PyTorch

```python
import torch
import torchvision.models as models

# Load pre-trained ResNet50
model = models.resnet50(pretrained=True)
model.fc = torch.nn.Linear(2048, 10)  # 10 breeds

# Fine-tune on our dataset
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(50):
    train(model, train_loader, optimizer, criterion)
    accuracy = evaluate(model, test_loader)
    print(f"Epoch {epoch}: Accuracy = {accuracy:.1f}%")
```

---

## 👥 Team

### Project Contributors

- **Parth Sharma** (1MS23ET038)
- **Aritra Ray** (1MS23ET012)
- **Kabir Anand** (1MS23ET026)
- **Manjeet Roy** (1MS23ET029)

### Institution

Department of Electronics and Telecommunication Engineering  
Academic Year: 2025

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📖 References

### Academic Papers

- Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection
- Ojala, T., et al. (1996). A Comparative Study of Texture Measures with Classification Based on Feature Distributions
- Cortes, C., & Vapnik, V. (1995). Support-Vector Networks

### Datasets

- Oxford-IIIT Pet Dataset (Parkhi et al., 2012)
- Source: Visual Geometry Group, University of Oxford

### Libraries

- OpenCV: https://opencv.org/
- Scikit-learn: https://scikit-learn.org/
- Streamlit: https://streamlit.io/
- Scikit-image: https://scikit-image.org/

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Data collection and labeling
- Feature engineering
- Algorithm optimization
- Documentation enhancements
- Testing and validation
- Bug fixes

Please open an issue or submit a pull request on GitHub.

---

## 📞 Contact

For questions, issues, or collaboration:

- Open a GitHub issue
- Contact project maintainers
- See [DOCUMENTATION.md](DOCUMENTATION.md) for technical details

---

**Version**: 1.0  
**Last Updated**: November 30, 2025  
**Status**: Active Development

---

Made with ❤️ using classical machine learning techniques
