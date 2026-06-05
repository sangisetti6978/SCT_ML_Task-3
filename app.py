import streamlit as st
import numpy as np
import joblib
import json
import os
import cv2
from PIL import Image

st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="wide"
)

@st.cache_resource
def load_model():
    svm = joblib.load(
        'models/svm_model.pkl')
    pca = joblib.load(
        'models/pca.pkl')
    with open('models/model_info.json') as f:
        info = json.load(f)
    return svm, pca, info

try:
    svm_model, pca, model_info = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error: {e}")

st.title("🐾 Cat vs Dog Classifier")
st.markdown("#### SkillCraft Technology Internship — Task 03")
st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Classify Image",
    "📊 Performance",
    "📈 Visualizations",
    "ℹ️ About"
])

with tab1:
    st.header("Upload Image to Classify")
    uploaded_file = st.file_uploader(
        "Choose cat or dog image...",
        type=['jpg','jpeg','png']
    )

    if uploaded_file and model_loaded:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Your Image")
            image = Image.open(uploaded_file)
            st.image(
                image,
                use_container_width=True)

        with col2:
            st.subheader("Result")

            # Process image
            img = image.resize((64,64))
            img = img.convert('RGB')
            
            # Convert RGB to BGR to match training data (trained with cv2)
            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            img_array = img_bgr.flatten()
            img_norm = img_array.astype('float32') / 255.0
            img_pca = pca.transform(
                img_norm.reshape(1,-1))

            # Predict
            prediction = svm_model.predict(
                img_pca)[0]
            probability = (
                svm_model.predict_proba(
                    img_pca)[0])

            if prediction == 0:
                st.success(
                    "## 🐱 This is a CAT!")
                confidence = probability[0]*100
            else:
                st.success(
                    "## 🐶 This is a DOG!")
                confidence = probability[1]*100

            st.metric(
                "Confidence",
                f"{confidence:.1f}%")

            col_a, col_b = st.columns(2)
            col_a.metric(
                "🐱 Cat",
                f"{probability[0]*100:.1f}%")
            col_b.metric(
                "🐶 Dog",
                f"{probability[1]*100:.1f}%")

    else:
        st.info(
            "👆 Upload a cat or dog image!")

with tab2:
    st.header("Model Performance")
    if model_loaded:
        c1,c2,c3 = st.columns(3)
        c1.metric(
            "Accuracy",
            f"{model_info['accuracy']*100:.1f}%")
        c2.metric(
            "Training Images",
            model_info['train_size'])
        c3.metric(
            "Testing Images",
            model_info['test_size'])

        st.markdown("""
        ### Model Details:
        - **Algorithm:** SVM with RBF Kernel
        - **PCA Components:** 100
        - **Image Size:** 64x64 pixels
        - **Classes:** Cat and Dog
        - **Training:** 800 images
        - **Testing:** 200 images
        """)

with tab3:
    st.header("Visualizations")
    if os.path.exists(
        'images/confusion_matrix.png'):
        col1, col2 = st.columns(2)
        with col1:
            st.image(
                'images/confusion_matrix.png',
                caption='Confusion Matrix',
                use_container_width=True)
        with col2:
            st.image(
                'images/sample_images.png',
                caption='Sample Images',
                use_container_width=True)
    else:
        st.warning("Images not found!")

with tab4:
    st.header("About")
    st.markdown("""
    ### 🐾 Cat vs Dog Classification

    **Task Description:**
    Implement SVM to classify images
    of cats and dogs from Kaggle dataset.

    **Dataset:**
    - Source: Microsoft Cats vs Dogs
    - Images Used: 500 cats + 500 dogs
    - Total: 1000 images

    **Algorithm:**
    Support Vector Machine with RBF kernel

    **Process:**
    1. Load and resize images to 64x64
    2. Flatten to 12288 features
    3. Normalize pixel values 0-1
    4. Apply PCA reduce to 100 features
    5. Train SVM classifier
    6. Evaluate on test images

    **Tech Stack:**
    - Python 3.12
    - Scikit-learn
    - PIL and NumPy
    - Matplotlib and Seaborn
    - Streamlit

    **Intern:** Your Name Here
    **Company:** SkillCraft Technology
    **Task:** 03 — SVM Classification
    """)