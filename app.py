"""
Streamlit Web Application for Pet Breed and Mood Detection
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
from pathlib import Path

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

try:
    from src.predict import PetPredictor
except:
    from predict import PetPredictor

# Page configuration
st.set_page_config(
    page_title="Pet Breed & Mood Detection",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        font-size: 1.2rem;
        border-radius: 10px;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .breed-result {
        color: #1f77b4;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .mood-result {
        color: #ff7f0e;
        font-size: 1.5rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize predictor
@st.cache_resource
def load_predictor():
    """Load the predictor model (cached)"""
    try:
        predictor = PetPredictor()
        return predictor
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None

def process_image(image_file):
    """Convert uploaded file to OpenCV format"""
    # Read image file
    image = Image.open(image_file)
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array
    image_np = np.array(image)
    
    # Convert RGB to BGR for OpenCV
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    return image_np, image_bgr

def main():
    """Main application"""
    
    # Header
    st.title("🐾 Pet Breed & Mood Detection")
    st.markdown("### Using Machine Learning and Image Processing")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("About the Project")
        st.markdown("""
        This application uses **Classical Machine Learning** techniques to:
        - 🐕 Classify pet breeds (10 classes)
        - 😊 Detect pet moods (4 classes)
        
        **Features Used:**
        - HOG (Histogram of Oriented Gradients)
        - LBP (Local Binary Patterns)
        - Color Histograms
        - Haar Cascades
        
        **ML Algorithms:**
        - Support Vector Machine (SVM)
        - Random Forest
        - K-Nearest Neighbors (KNN)
        - Decision Tree
        """)
        
        st.markdown("---")
        st.markdown("**Team Members:**")
        st.markdown("""
        - Parth Sharma
        - Aritra Ray
        - Kabir Anand
        - Manjeet Roy
        """)
        
        st.markdown("---")
        st.info("💡 Upload an image of a pet to get started!")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📸 Upload Pet Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload an image of a dog or cat"
        )
        
        # Sample images section
        st.markdown("---")
        st.subheader("Or try sample images:")
        
        sample_col1, sample_col2, sample_col3 = st.columns(3)
        
        with sample_col1:
            if st.button("🐕 Dog Sample"):
                st.info("Please upload your own image")
        with sample_col2:
            if st.button("🐈 Cat Sample"):
                st.info("Please upload your own image")
        with sample_col3:
            if st.button("🐾 Random Pet"):
                st.info("Please upload your own image")
    
    with col2:
        st.header("📊 Detection Results")
        
        if uploaded_file is not None:
            # Display uploaded image
            image_rgb, image_bgr = process_image(uploaded_file)
            st.image(image_rgb, caption="Uploaded Image", use_column_width=True)
            
            # Predict button
            if st.button("🔍 Analyze Pet", key="predict"):
                with st.spinner("Analyzing image..."):
                    # Load predictor
                    predictor = load_predictor()
                    
                    if predictor is None:
                        st.error("⚠️ Models not loaded. Please train the models first.")
                        st.info("""
                        To train the models:
                        1. Run: `python src/data_collection.py`
                        2. Run: `python src/train_breed_model.py`
                        3. Run: `python src/train_mood_model.py`
                        """)
                        return
                    
                    # Get predictions
                    try:
                        results = predictor.predict(image_bgr)
                        
                        # Display results
                        st.success("✅ Analysis Complete!")
                        
                        # Breed result
                        st.markdown("---")
                        st.markdown("### 🐾 Breed Detection")
                        if results['breed']:
                            st.markdown(
                                f"<div class='result-box'>"
                                f"<span class='breed-result'>{results['breed']}</span><br>"
                                f"<b>Confidence:</b> {results['breed_confidence']:.1f}%"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                            
                            # Confidence bar
                            st.progress(results['breed_confidence'] / 100)
                        else:
                            st.warning("Breed model not available")
                        
                        # Mood result
                        st.markdown("### 😊 Mood Detection")
                        if results['mood']:
                            # Mood emoji mapping
                            mood_emoji = {
                                'Happy': '😊',
                                'Sad': '😢',
                                'Angry/Aggressive': '😠',
                                'Relaxed/Neutral': '😌'
                            }
                            emoji = mood_emoji.get(results['mood'], '🐾')
                            
                            st.markdown(
                                f"<div class='result-box'>"
                                f"<span class='mood-result'>{emoji} {results['mood']}</span><br>"
                                f"<b>Confidence:</b> {results['mood_confidence']:.1f}%"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                            
                            # Confidence bar
                            st.progress(results['mood_confidence'] / 100)
                        else:
                            st.warning("Mood model not available")
                        
                        # Show any errors
                        if results['error']:
                            st.warning(f"⚠️ {results['error']}")
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        st.info("Make sure the models are trained and saved in the models/ directory")
        
        else:
            st.info("👆 Please upload an image to begin analysis")
            
            # Show breed and mood classes
            st.markdown("---")
            st.subheader("Supported Classes")
            
            with st.expander("🐕 Breed Classes (10)"):
                breeds = [
                    "Labrador Retriever", "German Shepherd", "Golden Retriever",
                    "Pug", "Beagle", "Siberian Husky", "Bulldog",
                    "Persian Cat", "Siamese Cat", "Bengal Cat"
                ]
                for breed in breeds:
                    st.markdown(f"- {breed}")
            
            with st.expander("😊 Mood Classes (4)"):
                moods = ["Happy", "Sad", "Angry/Aggressive", "Relaxed/Neutral"]
                for mood in moods:
                    st.markdown(f"- {mood}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p><b>Pet Breed and Mood Detection System</b></p>
        <p>Department of Electronics and Telecommunication Engineering</p>
        <p>Digital Image Analysis using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
