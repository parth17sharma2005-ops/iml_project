# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Download Dataset

Run the data collection script to download the Oxford-IIIT Pet Dataset:

```bash
python src/data_collection.py
```

This will:
- Download the pet images dataset
- Organize images by breed
- Create directory structure for mood classification

**Note:** You'll need to manually collect and organize mood-labeled images in the `data/processed/moods/` directory, or the system will use synthetic data for demonstration.

## Step 3: Train Models

### Train Breed Classification Model:
```bash
python src/train_breed_model.py
```

This will:
- Extract features from breed images
- Train multiple ML models (SVM, Random Forest, KNN)
- Save the best model
- Expected accuracy: 80-90%

### Train Mood Classification Model:
```bash
python src/train_mood_model.py
```

This will:
- Extract features from mood images
- Train multiple ML models (SVM, Decision Tree, Naive Bayes)
- Save the best model
- Expected accuracy: 75-85%

## Step 4: Run the Web Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

1. Upload a pet image (JPG, PNG)
2. Click "Analyze Pet"
3. View the predicted breed and mood with confidence scores

## Project Structure

```
iml_project/
├── app.py                  # Streamlit web interface
├── requirements.txt        # Python dependencies
├── README.md              # Main documentation
├── QUICKSTART.md          # This file
├── data/
│   ├── raw/               # Downloaded raw data
│   └── processed/         # Organized data
│       ├── breeds/        # Images by breed
│       └── moods/         # Images by mood
├── models/                # Trained ML models
│   ├── breed_classifier.pkl
│   └── mood_classifier.pkl
└── src/
    ├── data_collection.py      # Dataset download
    ├── preprocessing.py         # Image preprocessing
    ├── feature_extraction.py    # Feature engineering
    ├── train_breed_model.py     # Breed model training
    ├── train_mood_model.py      # Mood model training
    └── predict.py              # Prediction interface
```

## Features

### Image Preprocessing
- Resize to 256×256
- Gaussian/Median filtering for noise reduction
- Contrast enhancement using CLAHE
- Face detection and cropping for mood

### Feature Extraction
- **HOG**: Shape and edge features
- **LBP**: Texture and fur pattern
- **Color Histograms**: RGB/HSV color features
- **Haar Cascades**: Face and eye detection

### ML Algorithms
- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

## Troubleshooting

### Models not found
If you see "Models not loaded" error:
1. Make sure you've run the training scripts
2. Check that `.pkl` files exist in the `models/` directory

### No images found
If training scripts can't find images:
1. Run `data_collection.py` first
2. Check that images exist in `data/processed/breeds/`
3. Manually organize some images if needed

### Low accuracy
To improve accuracy:
1. Collect more training images
2. Use better quality images
3. Manually organize mood images instead of using synthetic data
4. Adjust hyperparameters in training scripts

## Next Steps

1. **Collect Mood Data**: Manually organize pet images by mood
2. **Improve Models**: Fine-tune hyperparameters
3. **Add Features**: Implement additional features like SIFT, SURF
4. **Deploy**: Host on cloud platforms (Streamlit Cloud, Heroku)
5. **Mobile App**: Create mobile version using Kivy or React Native

## Support

For issues or questions:
- Check the main README.md
- Review error messages in terminal
- Ensure all dependencies are installed
- Verify Python version (3.8+)
