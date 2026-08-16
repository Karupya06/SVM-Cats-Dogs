import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# Dataset paths
# -----------------------------
CAT_DIR = "dataset/cats"
DOG_DIR = "dataset/dogs"

IMG_SIZE = 64
MAX_IMAGES_PER_CLASS = 2500


# -----------------------------
# Load images
# -----------------------------
X = []
y = []

print("Loading cat images...")

cat_files = os.listdir(CAT_DIR)[:MAX_IMAGES_PER_CLASS]

for file in cat_files:
    path = os.path.join(CAT_DIR, file)

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0

    X.append(img.flatten())
    y.append(0)


print("Loading dog images...")

dog_files = os.listdir(DOG_DIR)[:MAX_IMAGES_PER_CLASS]

for file in dog_files:
    path = os.path.join(DOG_DIR, file)

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0

    X.append(img.flatten())
    y.append(1)


# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

print("\nTotal images:", len(X))
print("Cats:", np.sum(y == 0))
print("Dogs:", np.sum(y == 1))


# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))


# -----------------------------
# Train SVM
# -----------------------------
print("\nTraining SVM model...")

model = LinearSVC(max_iter=5000)

model.fit(X_train, y_train)

print("SVM training completed!")


# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)


# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)


import os
import cv2
import numpy as np

from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler


# ==========================================
# SETTINGS
# ==========================================

DATASET_PATH = "dataset"

IMG_SIZE = 64

MAX_IMAGES_PER_CLASS = 2500


# ==========================================
# EXTRACT HOG FEATURES
# ==========================================

def extract_features(image):

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        channel_axis=2
    )

    return features


# ==========================================
# LOAD DATASET
# ==========================================

def load_images():

    X = []
    y = []

    # --------------------------------------
    # CAT IMAGES
    # --------------------------------------

    cat_path = os.path.join(DATASET_PATH, "cats")

    print("Loading cat images...")

    cat_files = os.listdir(cat_path)

    count = 0

    for file in cat_files:

        if count >= MAX_IMAGES_PER_CLASS:
            break

        file_path = os.path.join(cat_path, file)

        image = cv2.imread(file_path)

        # Skip corrupted/unreadable images
        if image is None:
            continue

        try:

            features = extract_features(image)

            X.append(features)

            # Cat = 0
            y.append(0)

            count += 1

        except Exception:
            continue

    print("Cats loaded:", count)


    # --------------------------------------
    # DOG IMAGES
    # --------------------------------------

    dog_path = os.path.join(DATASET_PATH, "dogs")

    print("Loading dog images...")

    dog_files = os.listdir(dog_path)

    count = 0

    for file in dog_files:

        if count >= MAX_IMAGES_PER_CLASS:
            break

        file_path = os.path.join(dog_path, file)

        image = cv2.imread(file_path)

        # Skip corrupted/unreadable images
        if image is None:
            continue

        try:

            features = extract_features(image)

            X.append(features)

            # Dog = 1
            y.append(1)

            count += 1

        except Exception:
            continue

    print("Dogs loaded:", count)

    return np.array(X), np.array(y)


# ==========================================
# MAIN PROGRAM
# ==========================================

print("========================================")
print("       CAT vs DOG SVM CLASSIFIER")
print("========================================")


# ==========================================
# LOAD DATA
# ==========================================

X, y = load_images()

print()
print("Total images:", len(X))
print("Feature size:", X.shape)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print()
print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# ==========================================
# FEATURE SCALING
# ==========================================

print()
print("Scaling features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


# ==========================================
# TRAIN SVM MODEL
# ==========================================

print()
print("Training SVM model...")
print("Please wait...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

model.fit(X_train, y_train)

print()
print("SVM training completed!")


# ==========================================
# PREDICTION ON TEST DATA
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print()
print("========================================")
print("MODEL ACCURACY:", accuracy)
print("ACCURACY (%):", accuracy * 100)
print("========================================")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print()
print("Classification Report:")
print()

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cat", "Dog"]
    )
)


# ==========================================
# PREDICT A NEW IMAGE
# ==========================================

print()
print("========================================")
print("       PREDICT A NEW IMAGE")
print("========================================")

image_path = input(
    "\nEnter the full path of a Cat/Dog image: "
)


# Load image
image = cv2.imread(image_path)


if image is None:

    print()
    print("ERROR: Could not load the image.")
    print("Please check the image path.")


else:

    try:

        # Extract HOG features
        features = extract_features(image)

        # Convert to 2D
        features = features.reshape(1, -1)

        # Scale using the same scaler
        features = scaler.transform(features)

        # Predict
        prediction = model.predict(features)

        print()
        print("========================================")

        if prediction[0] == 0:

            print("Prediction: CAT")

        else:

            print("Prediction: DOG")

        print("========================================")


    except Exception as e:

        print()
        print("Error while predicting:", e)