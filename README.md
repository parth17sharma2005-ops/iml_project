# Pet Breed and Mood Detection using Machine Learning and Image Processing

## Project Overview
This project implements a lightweight solution for classifying pet breeds and detecting their emotional mood using Digital Image Processing and Classical Machine Learning techniques (without deep learning/CNN).

## Team Members
- Parth Sharma (1MS23ET038)
- Aritra Ray (1MS23ET012)
- Kabir Anand (1MS23ET026)
- Manjeet Roy (1MS23ET029)

## Features
- **Breed Classification**: Detects 10 different pet breeds
- **Mood Detection**: Classifies mood into 4 categories (Happy, Sad, Angry/Aggressive, Relaxed/Neutral)
- **Classical ML**: Uses SVM, KNN, Random Forest, Decision Tree
- **Feature Extraction**: HOG, LBP, Color Histograms, Haar Cascades
- **User Interface**: Streamlit-based web application

## Breed Classes (10)
1. Labrador Retriever
2. German Shepherd
3. Golden Retriever
4. Pug
5. Beagle
6. Siberian Husky
7. Bulldog
8. Persian Cat
9. Siamese Cat
10. Bengal Cat

## Mood Classes (4)
1. Happy
2. Sad
3. Angry/Aggressive
4. Relaxed/Neutral

## Project Structure
```
iml_project/
├── data/
│   ├── raw/              # Raw images from dataset
│   ├── processed/        # Preprocessed images
│   └── features/         # Extracted features
├── models/               # Trained ML models
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── train_breed_model.py
│   ├── train_mood_model.py
│   └── predict.py
├── app.py               # Streamlit UI
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository or navigate to project folder
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Collection
Download the Oxford-IIIT Pet Dataset or collect images:
```bash
python src/data_collection.py
```

### 2. Train Models
```bash
# Train breed detection model
python src/train_breed_model.py

# Train mood detection model
python src/train_mood_model.py
```

### 3. Run the Application
```bash
streamlit run app.py
```

## Expected Results
- Breed detection accuracy: 80-90%
- Mood detection accuracy: 75-85%
- Real-time prediction with confidence scores

## Applications
- Veterinary hospitals and pet clinics
- Smart pet monitoring systems
- Animal shelters and adoption centers
- Behavior analysis for pet trainers
- Wildlife monitoring systems

## Future Enhancements
- Voice/bark/meow emotion detection
- Health issue prediction
- Multi-pet detection
- Mobile application
- IoT integration

## Technologies Used
- Python 3.8+
- OpenCV
- scikit-learn
- scikit-image
- Streamlit
- NumPy, Pandas
- Matplotlib, Seaborn

## License
Educational Project - Department of Electronics and Telecommunication Engineering
