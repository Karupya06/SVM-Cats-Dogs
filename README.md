README.md
🐱🐶 SVM Cats vs Dogs Image Classification

📌 Project Overview

This project uses a Support Vector Machine (SVM) machine learning algorithm to classify images into two categories:

- 🐱 Cat
- 🐶 Dog

The images are processed and converted into numerical features before being given to the SVM classifier. The trained model can also predict whether a new image is a cat or a dog.

---

🎯 Objectives

- Build an image classification model using SVM.
- Preprocess cat and dog images.
- Train and test the machine learning model.
- Evaluate the model using accuracy and a classification report.
- Predict the class of a new, unseen image.

---

🛠️ Technologies Used

- Python
- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Seaborn

---

🧠 Machine Learning Algorithm

Support Vector Machine (SVM)

SVM is a supervised machine learning algorithm commonly used for classification problems.

In this project, SVM learns the differences between cat and dog image features and creates a decision boundary to classify new images.

---

📂 Project Structure

SVM_Cats_Dogs/
│
├── dataset/
│   ├── cats/
│   └── dogs/
│
├── svm_cats_dogs.py
├── requirements.txt
├── README.md
└── .gitignore

«Note: The dataset may be excluded from the GitHub repository if it is too large.»

---

📊 Dataset

The project uses a dataset containing images of:

- Cats
- Dogs

The images are loaded from their respective folders and processed before model training.

Example:

dataset/
├── cats/
│   ├── cat1.jpg
│   ├── cat2.jpg
│   └── ...
│
└── dogs/
    ├── dog1.jpg
    ├── dog2.jpg
    └── ...

---

⚙️ How the Project Works

1. Load Images

Images are loaded from the "cats" and "dogs" folders using OpenCV.

2. Resize Images

All images are resized to the same dimensions so that they can be processed consistently.

3. Convert Images into Features

The image data is converted into numerical arrays that can be used by the SVM model.

4. Split the Dataset

The dataset is divided into:

- Training data
- Testing data

5. Train the SVM Model

The SVM classifier is trained using the training images.

6. Evaluate the Model

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report

7. Predict New Images

The trained model can classify a new image as either:

Prediction: CAT

or

Prediction: DOG

---

📈 Model Performance

The SVM model achieved approximately 78% accuracy on the test dataset.

Evaluation Metrics

The project generates a classification report containing:

- Precision
- Recall
- F1-score
- Support

The exact values may vary depending on the dataset, image preprocessing, train-test split, and model parameters.

---

🔮 Sample Predictions

Cat Image

================================
Prediction: CAT
================================

Dog Image

================================
Prediction: DOG
================================

The model was successfully tested with both cat and dog images.

---

🚀 How to Run the Project

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2: Open the Project

Open the project folder in VS Code.

Step 3: Install Required Libraries

Run:

pip install -r requirements.txt

Step 4: Run the Python Program

python svm_cats_dogs.py

Step 5: Enter an Image Path

When prompted:

Enter the full path of a Cat/Dog image:

Enter the complete path of your image.

Example:

C:\Users\YourName\Desktop\SVM_Cats_Dogs\cat.jpg

The program will display the prediction.

---

💻 Example Output

Accuracy: 0.78

Classification Report:

              precision    recall    f1-score

CAT              ...
DOG              ...

================================
PREDICT A NEW IMAGE
================================

Enter the full path of a Cat/Dog image:
C:\...\cat.jpg

================================
Prediction: CAT
================================

For a dog image:

================================
Prediction: DOG
================================

---

📦 Requirements

The required Python libraries are listed in "requirements.txt".

Install them using:

pip install -r requirements.txt

---

📌 Important Note

This project is created for educational and machine learning practice purposes.

The accuracy of an SVM image classifier can be improved by using:

- More training images
- Better image preprocessing
- Feature extraction techniques
- Hyperparameter tuning
- More advanced machine learning or deep learning models

---

🔮 Future Improvements

Possible improvements include:

- Increase the size of the training dataset.
- Improve image preprocessing.
- Use feature extraction methods such as HOG.
- Tune SVM hyperparameters.
- Add a graphical user interface.
- Compare SVM with CNN-based image classification.
- Improve prediction accuracy.

---

👨‍💻 Author

Sai Karupya

B.Tech Student | Machine Learning Enthusiast

---

⭐ Project

This project was developed as part of the SkillCraft Technology Machine Learning Internship.

If you find this project useful, feel free to ⭐ the repository.