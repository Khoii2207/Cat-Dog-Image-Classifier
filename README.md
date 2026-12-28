# Cat & Dog Image Classifier (CNN)

A Deep Learning project designed to classify images using a Convolutional Neural Network (CNN). This repository serves as an educational implementation to understand the fundamentals of computer vision, neural network architectures, and image processing workflows.

<img width="960" height="1280" alt="image" src="https://github.com/user-attachments/assets/3e1502d7-e9ed-4fbf-805c-913d6426aeae" />

## 🚀 Features

* **Image Classification:** Accurately classifies input images (specifically tested on external dog images) using a trained CNN model.
* **Custom Data Preprocessing:** Includes pipelines for image resizing, normalization, and data augmentation to improve model generalization.
* **Model Training & Evaluation:** Scripts to train the model from scratch, track training/validation accuracy and loss, and visualize performance metrics.
* **Inference on External Images:** Supports loading a saved model to make predictions on new, unseen images outside the training/validation dataset.

## 🎯 Learning Objectives

The primary goal of this project is educational. Through building and running this project, you will learn:
1. **CNN Fundamentals:** Understanding how convolutional layers, pooling layers, and activation functions work together to extract spatial features from images.
2. **Data Handling:** Managing image datasets, applying data augmentation techniques, and preparing batches for training.
3. **Inference Pipeline:** Preprocessing a single external image (such as a test photo of a dog) to match the model's expected input shape for real-world prediction.

## 📂 Project Structure

```text
Project 3 Dog and Cat Classification/
├── __pycache__/              # Python compiled bytecode cache
├── PetImages/                # Dataset directory containing Cat and Dog images
├── DogCat_model.keras        # Saved trained Keras CNN model
├── DogCatApp.py              # Main application script for running predictions
├── Image_Edit.py             # Image preprocessing and editing utilities
├── image.png                 # External test image (e.g., a dog) for inference
├── Model_nice.ipynb          # Jupyter Notebook for model building, training & evaluation
└── README.md                 # Project documentation
```

## 🧠 CNN Model Overview

The project utilizes a sequential Convolutional Neural Network (CNN) tailored for binary/multi-class image classification. A typical forward pass follows this architecture:

1. **Input Layer:** Accepts RGB images resized to a fixed dimension (e.g., $150 \times 150 \times 3$).
2. **Feature Extraction Blocks (Convolutional + Pooling):**
   * **Conv2D Layers:** Apply learnable filters with ReLU activation ($f(x) = \max(0, x)$) to detect edges, textures, and higher-level shapes.
   * **MaxPooling2D Layers:** Downsample feature maps to reduce spatial dimensions and computational complexity while retaining important features.
3. **Flattening & Classification Head:**
   * **Flatten Layer:** Converts the 2D feature maps into a 1D feature vector.
   * **Dense (Fully Connected) Layers:** Learn non-linear combinations of the extracted features.
   * **Dropout Layer:** Randomly drops a fraction of neurons during training to prevent overfitting.
   * **Output Layer:** Outputs the final class probabilities using a Sigmoid (binary) or Softmax (multi-class) activation function.

## 🧪 Testing with External Images

The project includes an external test image of a **dog** located at the root or inside `test_images/` (e.g., `dog_test.jpg`). This image is completely unseen by the model during training and is used to verify the model's real-world inference capabilities.

## Conclusion
This is a personal project indicating my own academic knowledge on deep learning model especially CNN method. 

