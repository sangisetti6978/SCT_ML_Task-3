# 🐱🐶 Cat vs Dog Classifier

A machine learning web application that classifies images of cats and dogs using SVM (Support Vector Machine) with PCA (Principal Component Analysis) dimensionality reduction.

**Part of:** SkillCraft Technology Internship — Task 03

---

## 📋 Features

- **🔮 Image Classification** - Upload cat or dog images for instant classification
- **📊 Model Performance** - View accuracy metrics and training statistics
- **📈 Visualizations** - See PCA analysis and data distribution
- **ℹ️ About** - Project information and model details
- **⚡ Real-time Predictions** - Get confidence scores with probability breakdown

---

## 🏗️ Project Structure

```
Task03/
├── app.py                          # Streamlit web application
├── train_models.py                 # Model training script
├── README.md                       # This file
├── models/
│   ├── svm_model.pkl              # Trained SVM classifier
│   ├── pca.pkl                    # Trained PCA transformer
│   └── model_info.json            # Model metadata
├── dataset/
│   ├── cats/                      # Cat training images
│   └── dogs/                      # Dog training images
├── images/                        # Generated visualizations
├── logs/                          # Application logs
├── results/                       # Prediction results
├── Task03_CatDogClassification.ipynb  # Original Jupyter notebook
└── .venv/                         # Python virtual environment
```

---

## 🔧 Prerequisites

- Python 3.8+
- pip (Python package manager)
- Virtual environment (recommended)

---

## 📦 Installation

### 1. Clone/Setup the Project
```bash
cd d:\Task03
```

### 2. Create Virtual Environment (if not already created)
```bash
python -m venv .venv
```

### 3. Activate Virtual Environment
**Windows:**
```bash
.venv\Scripts\activate
```

**Mac/Linux:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install streamlit numpy scikit-learn opencv-python pillow joblib pandas matplotlib seaborn
```

---

## 🚀 Running the Application

### Option 1: Direct Command
```bash
streamlit run app.py
```

### Option 2: Using Python Module
```bash
python -m streamlit run app.py
```

The app will start at **http://localhost:8501**

---

## 🤖 Model Training

To retrain the models with your own dataset:

```bash
python train_models.py
```

**Training script does:**
- Loads images from `dataset/cats` and `dataset/dogs`
- Applies PCA (100 components, 83.9% variance retention)
- Trains SVM classifier with RBF kernel
- Saves models to `models/` directory
- Generates performance metrics

### Training Configuration
- **Image Size:** 64×64 pixels
- **PCA Components:** 100
- **SVM Kernel:** RBF
- **SVM C Parameter:** 10
- **Train/Test Split:** 80/20
- **Dataset Limit:** 500 images per class (1000 total)

---

## 📊 Model Performance

- **Accuracy:** 62.5%
- **Training Images:** 800
- **Testing Images:** 200
- **Variance Kept (PCA):** 83.9%
- **Precision (Cat):** 0.64
- **Precision (Dog):** 0.61

---

## 🎯 How It Works

### Image Processing Pipeline:
1. **Upload** - User uploads JPG/PNG image
2. **Resize** - Image resized to 64×64 pixels
3. **Color Conversion** - RGB → BGR (matches training format)
4. **Normalization** - Pixel values normalized to 0-1 range
5. **PCA Transform** - 12,288 features → 100 principal components
6. **SVM Prediction** - Classifier predicts class with probability
7. **Display** - Results shown with confidence score

---

## 📁 File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit web application with UI and inference |
| `train_models.py` | Script to train and save SVM + PCA models |
| `models/svm_model.pkl` | Serialized SVM classifier model |
| `models/pca.pkl` | Serialized PCA transformer |
| `models/model_info.json` | Metadata about model performance |
| `Task03_CatDogClassification.ipynb` | Original Jupyter notebook with full workflow |

---

## 🐛 Troubleshooting

### Issue: "No module named 'streamlit'"
**Solution:** Install dependencies
```bash
pip install streamlit
```

### Issue: "PCA object has no attribute 'components_'"
**Solution:** Retrain models
```bash
python train_models.py
```

### Issue: Model predictions seem inverted
**Solution:** This is fixed - app now converts RGB → BGR to match training data

### Issue: App not loading
**Solution:** Kill and restart Streamlit
```bash
# Kill existing process and restart
streamlit run app.py
```

---

## 🔄 Workflow

### Training Phase
```
Raw Images (1000)
    ↓
Image Loading & Resizing (64×64)
    ↓
Data Flattening & Normalization
    ↓
PCA Dimensionality Reduction (12288 → 100 features)
    ↓
Train-Test Split (80/20)
    ↓
SVM Training (RBF Kernel)
    ↓
Save Models (pkl files)
```

### Inference Phase
```
User Upload
    ↓
Image Processing (same as training)
    ↓
PCA Transform
    ↓
SVM Prediction
    ↓
Display Results with Confidence
```

---

## 📚 Technologies Used

- **Streamlit** - Web UI framework
- **scikit-learn** - Machine learning (SVM, PCA)
- **OpenCV** - Image processing
- **NumPy** - Numerical computations
- **Pillow** - Image handling
- **Matplotlib/Seaborn** - Visualizations
- **joblib** - Model serialization

---

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ Image preprocessing and normalization
- ✅ Dimensionality reduction with PCA
- ✅ Classification with SVM
- ✅ Model training and evaluation
- ✅ Web application development with Streamlit
- ✅ Model serialization and deployment

---

## 📝 Notes

- Model accuracy is 62.5% - improvements possible with:
  - Larger dataset
  - Better hyperparameter tuning
  - Augmented training data
  - Deep learning models (CNN)

- Color space consistency (RGB↔BGR) is critical for accurate predictions

- Images are processed identically during training and inference

---

## 📞 Support

For issues or questions:
1. Check the **Troubleshooting** section
2. Review the Jupyter notebook for detailed workflow
3. Examine logs in `logs/` directory

---

## 📄 License

SkillCraft Technology Internship Project

---

**Happy Classifying!** 🚀

