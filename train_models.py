import os
import cv2
import numpy as np
import joblib
import json
from datetime import datetime
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report

# Configuration
IMG_SIZE = 64
LIMIT = 500
RANDOM_STATE = 42

def load_images(folder, label, limit=None):
    """Load images from a folder and assign them a label"""
    images = []
    labels = []
    
    if not os.path.exists(folder):
        print(f"❌ Folder not found: {folder}")
        return images, labels
    
    all_files = [
        f for f in os.listdir(folder)
        if f.endswith(('.jpg', '.jpeg', '.png'))
    ]
    
    if limit:
        all_files = all_files[:limit]
    
    for file in all_files:
        try:
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)
            
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label)
        except Exception as e:
            print(f"Warning: Could not load {file}: {e}")
    
    return images, labels

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Load images
print("="*50)
print("    LOADING DATASET")
print("="*50)

print("Loading cat images...")
cat_imgs, cat_lbls = load_images('dataset/cats', 0, LIMIT)
print(f"✅ Cats loaded: {len(cat_imgs)}")

print("\nLoading dog images...")
dog_imgs, dog_lbls = load_images('dataset/dogs', 1, LIMIT)
print(f"✅ Dogs loaded: {len(dog_imgs)}")

all_images = cat_imgs + dog_imgs
all_labels = cat_lbls + dog_lbls

if len(all_images) == 0:
    print("❌ No images found! Check your dataset folder.")
    exit(1)

print(f"\n✅ Total images loaded: {len(all_images)}")
print(f"   Cats (label 0): {len(cat_imgs)}")
print(f"   Dogs (label 1): {len(dog_imgs)}")

# Flatten images
print("\n" + "="*50)
print("    PREPARING DATA")
print("="*50)

X = np.array(all_images)
y = np.array(all_labels)

print(f"Original shape: {X.shape}")
X_flat = X.reshape(X.shape[0], -1).astype('float32') / 255.0
print(f"Flattened and normalized: {X_flat.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_flat, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"\nTrain set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Train PCA
print("\n" + "="*50)
print("    TRAINING PCA")
print("="*50)

pca = PCA(n_components=100, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

variance = pca.explained_variance_ratio_.sum() * 100
print(f"✅ PCA trained")
print(f"   Variance kept: {variance:.1f}%")
print(f"   Shape after PCA: {X_train_pca.shape}")

# Train SVM
print("\n" + "="*50)
print("    TRAINING SVM")
print("="*50)

base_svm = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    random_state=RANDOM_STATE
)

svm_model = CalibratedClassifierCV(
    base_svm,
    cv=5
)

svm_model.fit(X_train_pca, y_train)
print(f"✅ SVM trained with calibrated probability estimates")

# Evaluate
print("\n" + "="*50)
print("    EVALUATION")
print("="*50)

y_pred = svm_model.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

# Save models
print("\n" + "="*50)
print("    SAVING MODELS")
print("="*50)

joblib.dump(svm_model, 'models/svm_model.pkl')
print("✅ svm_model.pkl saved")

joblib.dump(pca, 'models/pca.pkl')
print("✅ pca.pkl saved")

model_info = {
    'accuracy': float(accuracy),
    'img_size': IMG_SIZE,
    'n_components': 100,
    'kernel': 'rbf',
    'C': 10,
    'classes': ['Cat', 'Dog'],
    'train_size': len(X_train),
    'test_size': len(X_test),
    'total_images': len(all_images),
    'variance_kept': float(variance),
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

with open('models/model_info.json', 'w') as f:
    json.dump(model_info, f, indent=4)
print("✅ model_info.json saved")

print("\n" + "="*50)
print("    ALL FILES SAVED! ✅")
print("="*50)
