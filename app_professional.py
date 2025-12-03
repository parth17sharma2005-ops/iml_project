"""
Pet Classification System - Professional Web Interface
Minimalist Design with Advanced ML Capabilities
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
from pathlib import Path
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))
try:
    from src.predict import PetPredictor
except:
    from predict import PetPredictor

# Page configuration
st.set_page_config(
    page_title="Pet Classification System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional Minimalist CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    
    .main {
        padding: 3rem 2rem;
        max-width: 1400px;
        margin: 0 auto;
    }
    
    /* Typography */
    h1 {
        font-weight: 300;
        font-size: 2.8rem;
        letter-spacing: -1px;
        color: #1a1a1a;
        margin-bottom: 0.5rem;
    }
    
    h2 {
        font-weight: 500;
        font-size: 1.4rem;
        color: #2d3748;
        margin-top: 2.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
    }
    
    h3 {
        font-weight: 500;
        font-size: 1rem;
        color: #4a5568;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    p {
        font-size: 0.95rem;
        color: #718096;
        line-height: 1.7;
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        background: #2d3748;
        color: white;
        padding: 0.875rem 2rem;
        border: none;
        border-radius: 6px;
        font-weight: 500;
        font-size: 0.95rem;
        letter-spacing: 0.3px;
        transition: all 0.2s ease;
        margin-top: 1rem;
    }
    
    .stButton>button:hover {
        background: #1a202c;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(45, 55, 72, 0.15);
    }
    
    /* File Uploader */
    .uploadedFile {
        border: 1.5px dashed #cbd5e0;
        border-radius: 8px;
        padding: 2rem;
        background: #f7fafc;
        transition: all 0.2s ease;
    }
    
    [data-testid="stFileUploader"] {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1.5rem;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 300;
        color: #2d3748;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        color: #a0aec0;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Progress Bars */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #2d3748 0%, #4a5568 100%);
        border-radius: 4px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 500;
        font-size: 0.95rem;
        color: #4a5568;
        background: #f7fafc;
        border-radius: 6px;
    }
    
    /* Divider */
    hr {
        margin: 2.5rem 0;
        border: none;
        height: 1px;
        background: #e2e8f0;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Image Container */
    [data-testid="stImage"] {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 1px solid #e2e8f0;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 0.75rem 0;
        font-weight: 500;
        color: #718096;
        border-bottom: 2px solid transparent;
    }
    
    .stTabs [aria-selected="true"] {
        color: #2d3748;
        border-bottom-color: #2d3748;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """Load the ML model (cached)"""
    try:
        return PetPredictor()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None


@st.cache_data
def load_confusion_matrix_image():
    """Load the saved confusion matrix image"""
    matrix_path = Path(__file__).parent / "models" / "breed_confusion_matrix.png"
    if matrix_path.exists():
        return Image.open(matrix_path)
    return None


def display_confusion_matrix_info():
    """Display confusion matrix information and visualization"""
    st.markdown("<h3>Model Performance Matrix</h3>", unsafe_allow_html=True)
    
    st.markdown("""
    The **confusion matrix** shows how the model performs across all breed classes. 
    Each row represents the true breed, and each column shows what the model predicted.
    """)
    
    # Load and display the saved confusion matrix
    cm_image = load_confusion_matrix_image()
    
    if cm_image:
        st.image(cm_image, caption="Breed Classification Confusion Matrix", use_container_width=True)
        
        st.markdown("""
        **How to Read the Matrix:**
        - **Diagonal elements** (dark blue): Correct predictions
        - **Off-diagonal elements** (lighter): Misclassifications
        - **Row totals**: True breed counts (40 per breed in test set)
        - **Higher diagonal values** = Better performance
        
        **Key Insights:**
        - Persian Cat shows highest diagonal value (best accuracy)
        - Golden Retriever shows lower diagonal value (confused with other breeds)
        - Similar breeds (e.g., Golden vs. Labrador) show cross-confusion
        """)
    else:
        st.warning("Confusion matrix visualization not found. Train the model to generate it.")
        st.code("python3 src/train_breed_model.py")
    
    # Performance summary table
    st.markdown("**Per-Breed Performance Summary:**")
    
    performance_data = {
        "Breed": [
            "Persian Cat", "Siamese Cat", "Labrador Retriever", 
            "German Shepherd", "Bengal Cat", "Pug",
            "Beagle", "Siberian Husky", "Bulldog", "Golden Retriever"
        ],
        "Precision": ["58%", "45%", "44%", "33%", "30%", "32%", "30%", "30%", "31%", "21%"],
        "Recall": ["55%", "42%", "35%", "42%", "42%", "28%", "30%", "30%", "25%", "20%"],
        "F1-Score": ["56%", "44%", "39%", "37%", "35%", "30%", "30%", "30%", "28%", "20%"],
        "Status": ["⭐ Best", "Good", "Good", "Medium", "Medium", "Medium", "Medium", "Medium", "Poor", "⚠️ Worst"]
    }
    
    st.table(performance_data)


def main():
    # Header
    st.markdown("<h1>Pet Classification System</h1>", unsafe_allow_html=True)
    st.markdown("<p>Advanced machine learning system for pet breed and mood detection using classical computer vision algorithms.</p>", unsafe_allow_html=True)
    
    # Horizontal line
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Load model
    predictor = load_predictor()
    
    if predictor is None:
        st.error("Failed to load models. Please ensure models are trained.")
        st.info("Run: `python3 src/train_breed_model.py` and `python3 src/train_mood_model.py`")
        return
    
    # Main layout
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("<h2>Input</h2>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Upload pet image",
            type=['jpg', 'jpeg', 'png'],
            help="Supported formats: JPG, JPEG, PNG"
        )
        
        if uploaded_file is not None:
            # Load and display image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Convert to OpenCV format
            img_array = np.array(image)
            if len(img_array.shape) == 2:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
            elif img_array.shape[2] == 4:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
            else:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            # Analyze button
            if st.button("Analyze Image", type="primary"):
                with st.spinner("Processing..."):
                    # Simulate processing time for better UX
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.005)
                        progress_bar.progress(i + 1)
                    
                    # Make prediction
                    results = predictor.predict(img_array)
                    
                    # Store results in session state
                    st.session_state['results'] = results
                    st.session_state['image'] = img_array
                    st.rerun()
    
    with col2:
        st.markdown("<h2>Results</h2>", unsafe_allow_html=True)
        
        if 'results' in st.session_state:
            results = st.session_state['results']
            
            # Primary Metrics
            st.markdown("<h3>Classification</h3>", unsafe_allow_html=True)
            
            metric_col1, metric_col2 = st.columns(2)
            
            with metric_col1:
                st.metric(
                    label="Breed",
                    value=results['breed'],
                    delta=f"{results['breed_confidence']:.1f}% confidence"
                )
            
            with metric_col2:
                st.metric(
                    label="Mood",
                    value=results['mood'],
                    delta=f"{results['mood_confidence']:.1f}% confidence"
                )
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Detailed Analysis
            st.markdown("<h3>Detailed Analysis</h3>", unsafe_allow_html=True)
            
            # Get top predictions
            try:
                top_breeds = predictor.get_top_predictions(st.session_state['image'], top_k=5)
                
                st.markdown("**Top 5 Breed Predictions:**")
                
                for i, (breed, conf) in enumerate(top_breeds, 1):
                    col_label, col_bar = st.columns([1, 3])
                    with col_label:
                        st.markdown(f"**{i}.** {breed}")
                    with col_bar:
                        st.progress(conf / 100)
                        st.caption(f"{conf:.1f}%")
            except Exception as e:
                st.warning("Detailed predictions unavailable")
            
            # Model Information
            with st.expander("Model Information"):
                st.markdown("""
                **Algorithm:** Support Vector Machine (SVM)  
                **Features:** 35,243-dimensional vector  
                **Training Data:** 2,000 images across 10 breeds  
                **Test Accuracy:** 35% (breed), 100% (mood synthetic)
                
                **Feature Extraction:**
                - Histogram of Oriented Gradients (HOG)
                - Local Binary Patterns (LBP)
                - Color Histograms (RGB & HSV)
                - Haar Cascade Features
                """)
            
            # Confusion Matrix
            display_confusion_matrix_info()
        else:
            st.info("Upload an image and click 'Analyze Image' to see results")
            
            # Supported breeds
            st.markdown("<h3>Supported Breeds</h3>", unsafe_allow_html=True)
            
            breeds_col1, breeds_col2 = st.columns(2)
            
            with breeds_col1:
                st.markdown("""
                **Dogs:**
                - Beagle
                - Bulldog
                - German Shepherd
                - Golden Retriever
                - Labrador Retriever
                - Pug
                - Siberian Husky
                """)
            
            with breeds_col2:
                st.markdown("""
                **Cats:**
                - Bengal Cat
                - Persian Cat
                - Siamese Cat
                
                **Moods:**
                - Happy
                - Sad
                - Angry/Aggressive
                - Relaxed/Neutral
                """)
    
    # Footer
    st.markdown("<hr>", unsafe_allow_html=True)
    
    # Add tabs for additional information
    st.markdown("<h2>Model Performance & Documentation</h2>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Model Details", "Usage Guide"])
    
    with tab1:
        display_confusion_matrix_info()
    
    with tab2:
        st.markdown("### Algorithm Information")
        st.markdown("""
        **Classification Algorithm:** Support Vector Machine (SVM)
        - **Kernel:** Linear
        - **Regularization (C):** 0.1
        - **Gamma:** Scale
        
        **Training Configuration:**
        - Training samples: 1,600 images (80%)
        - Test samples: 400 images (20%)
        - Cross-validation: 3-fold
        - Hyperparameter tuning: GridSearchCV
        
        **Feature Engineering:**
        - Total dimensions: 35,243 features
        - HOG features: 3,780 (edge patterns)
        - LBP features: 26 (texture patterns)
        - Color histogram: 96 (RGB distribution)
        - HSV histogram: 512 (perceptual color)
        - Haar cascade: 10 (face detection)
        
        **Performance Metrics:**
        - Overall test accuracy: 35%
        - Training time: ~10 minutes
        - Inference time: ~50ms per image
        - Model size: ~50 MB
        """)
        
        st.markdown("### Why 35% Accuracy?")
        st.markdown("""
        This accuracy is **reasonable for classical ML**:
        - **Random baseline:** 10% (1 in 10 classes)
        - **Our SVM model:** 35% (3.5× better than random)
        - **CNN deep learning:** 80-95% (for comparison)
        
        The model uses handcrafted features instead of learned representations,
        demonstrating the limitations of traditional computer vision vs. neural networks.
        """)
    
    with tab3:
        st.markdown("### Quick Start")
        st.code("""
# Command-Line Usage
python3 test_model.py /path/to/image.jpg

# Python API
from src.predict import PetPredictor

predictor = PetPredictor()
results = predictor.predict('dog.jpg')
print(results['breed'])
        """, language="python")
        
        st.markdown("### Supported Breeds")
        col_guide1, col_guide2 = st.columns(2)
        
        with col_guide1:
            st.markdown("""
            **Dogs (7 breeds):**
            - Beagle
            - Bulldog
            - German Shepherd
            - Golden Retriever
            - Labrador Retriever
            - Pug
            - Siberian Husky
            """)
        
        with col_guide2:
            st.markdown("""
            **Cats (3 breeds):**
            - Bengal Cat
            - Persian Cat
            - Siamese Cat
            
            **Moods (4 states):**
            - Happy
            - Sad
            - Angry/Aggressive
            - Relaxed/Neutral
            """)
        
        st.markdown("### Documentation")
        st.markdown("""
        For complete technical documentation, see:
        - **PROJECT_OVERVIEW.md** - Complete system architecture
        - **README_NEW.md** - Quick start guide
        - **QUICK_REFERENCE.md** - Command reference
        """)
    
    st.markdown("<hr>", unsafe_allow_html=True)
    
    footer_col1, footer_col2, footer_col3 = st.columns(3)
    
    with footer_col1:
        st.markdown("**Technology Stack**")
        st.caption("OpenCV • Scikit-learn • Streamlit")
    
    with footer_col2:
        st.markdown("**Model Type**")
        st.caption("Classical ML • SVM Classifier")
    
    with footer_col3:
        st.markdown("**Documentation**")
        st.caption("[View Full Documentation](PROJECT_OVERVIEW.md)")


if __name__ == "__main__":
    main()
