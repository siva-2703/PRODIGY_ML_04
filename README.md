# PRODIGY_ML_04 - Hand Gesture Recognition using SVM

## 📌 Task
Develop a hand gesture recognition model that can accurately identify and classify different hand gestures from image data, enabling intuitive human-computer interaction and gesture-based control systems.

Dataset used: [LeapGestRecog](https://www.kaggle.com/gti-upm/leapgestrecog)

## 📂 Project Structure
PRODIGY_ML_04/
│── data/
│   └── leapGestRecog/
│── models/
│   ├── hand_gesture_svm.pkl
│   ├── confusion_matrix.png
│── notebooks/
│   ├── task04_hand_gesture.ipynb
│── README.md
│── requirements.txt
│── .gitignore

## ⚙️ Approach
1. Loaded LeapGestRecog dataset (10 gesture classes).
2. Preprocessed images (grayscale + resized to 64×64).
3. Flattened images into vectors.
4. Used **Pipeline**: StandardScaler → PCA (100 components) → SVM (RBF kernel).
5. Trained model on 80% data, tested on 20%.
6. Evaluated performance with accuracy, classification report, and confusion matrix.
7. Saved trained model (`hand_gesture_svm.pkl`).

## 📊 Results
- Accuracy: **~99.2%**
- Classification report showed strong performance across all 10 classes.
- Confusion Matrix indicates very few misclassifications.

## 🚀 Future Improvements
- Use CNNs for real-time gesture recognition.
- Extend to video stream input (webcam).
- Try data augmentation for robustness.
