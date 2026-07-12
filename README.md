# Histopathological Image Classification Using Sequential Image Processing and Transfer Learning Exploration

This project focuses on the automated classification of medical tissue images to detect lung and colon cancer. It uses a combination of classic image processing techniques and deep learning models to achieve high accuracy.

## Dataset Information
This project uses the LC25000 dataset, which is publicly available on Kaggle at the following link:
https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images

### Dataset Details
* Total Images: 25,000 images.
* Distribution: The dataset is perfectly balanced with 5,000 images per class.
* Image Dimensions: 768 x 768 pixels in original format, resized to 224 x 224 pixels for the models.
* Data Split: 80% of the data (20,000 images) is used for training the models, and 20% (5,000 images) is kept for validating the models.

### Target Classes
1. colon_aca: Colon adenocarcinoma (cancerous tissue).
2. colon_n: Benign colon tissue (healthy tissue).
3. lung_aca: Lung adenocarcinoma (cancerous tissue).
4. lung_n: Benign lung tissue (healthy tissue).
5. lung_scc: Lung squamous cell carcinoma (cancerous tissue).

---

## Step 1: Image Processing Pipeline

### 1. Grayscale Conversion
* How: The original color RGB images are converted into single-channel grayscale images.
* Why: Color details like staining variations can sometimes confuse a model. Converting to grayscale reduces computational complexity and focuses strictly on structural shapes.

### 2. Gaussian Blur Filtering
* How: A 5x5 Gaussian kernel smoothing filter is applied to the grayscale images.
* Why: Medical scan images often contain random background noise. This step smooths out minor imperfections while keeping important cellular borders intact.

### 3. Contrast Limited Adaptive Histogram Equalization (CLAHE)
* How: Local contrast enhancement is performed using a clip limit of 3.0 and a tile grid size of 8x8.
* Why: Standard histogram equalization can over-amplify background noise. CLAHE enhances contrast locally, making the boundaries of cell nuclei much sharper and easier to see.

### 4. Otsu's Thresholding
* How: An automated global thresholding algorithm calculates the best pixel value to separate foreground from background.
* Why: This separates the dark cell nuclei structures cleanly from the surrounding tissue background, creating a binary image that highlights tumor shapes.

---

## Step 2: Backbone Selection and Comparison

To find the most accurate model for this classification task, five different pre-trained deep learning networks were tested as feature extractors. All models were trained for a baseline of 5 epochs using a uniform classification head consisting of a Global Average Pooling layer, a Dense layer with 128 units, and a 5-unit Softmax layer.

### Backbone Performance Comparison
* EfficientNetB0: Train Accuracy 96.51%, Validation Accuracy 96.26%, Train Loss 0.0917, Validation Loss 0.1005. (Best overall performance).
* VGG16: Train Accuracy 95.07%, Validation Accuracy 93.96%, Train Loss 0.1251, Validation Loss 0.1562.
* ResNet50: Train Accuracy 94.01%, Validation Accuracy 92.08%, Train Loss 0.1510, Validation Loss 0.2106.
* MobileNetV2: Train Accuracy 91.82%, Validation Accuracy 88.42%, Train Loss 0.2094, Validation Loss 0.3017.
* DenseNet121: Train Accuracy 87.56%, Validation Accuracy 86.36%, Train Loss 0.3530, Validation Loss 0.3824.

Why EfficientNetB0 was chosen: EfficientNetB0 achieved the highest validation accuracy and the lowest validation loss during the baseline trial. It balances model parameters and extraction capabilities highly efficiently.

---

## Step 3: Component-Removal Ablation Study

An ablation study is a scientific experiment where parts of a system are removed one by one to see how much each part contributes to the final result. In this project, components were removed from the best setup (EfficientNetB0) to measure their value.

### Ablation Test Results
* Full Pipeline: 97.84% Validation Accuracy.
* Without Fine-Tuning: 96.26% Validation Accuracy.
* Without CLAHE Enhancement: 96.21% Validation Accuracy.
* Without Gaussian Blur Filtering: 95.97% Validation Accuracy.
* Without Otsu Thresholding Segmentation: 95.84% Validation Accuracy.

Why this matters: The ablation study proves that every single image enhancement step contributes positively to the system. Removing any preprocessing step leads to a drop in final accuracy.

---

## Step 4: Final Fine-Tuning and Evaluation

### Fine-Tuning Configuration
The chosen EfficientNetB0 model was fine-tuned for up to 25 epochs with early stopping monitored on validation loss. The training automatically stopped at epoch 9 because the model reached its optimal convergence state.

* Final Validation Accuracy: 97.84%
* Final Validation Loss: 0.0577

### Confusion Matrix Analysis
The final evaluation metrics show a global precision, recall, and F1-score of 0.98. The healthy tissue classes (colon_n and lung_n) scored a perfect 1.00 accuracy. The minor errors occurred when distinguishing between lung_aca and lung_scc, which is expected since those two cancer variants share highly similar cellular structures under a microscope.

---

## Repository Structure
* Histopathological_Image_Classification(232_15_473).ipynb: Main Jupyter notebook containing the pipeline code.
* Histopathological_Image_Classification_232_15_473_.pdf: The formal consolidated report.
* image_metrics.csv: Extracted pixel-level quality assurance data.
* README.md: Document explaining the project.

---

## Technical Dependencies
This project requires a Python environment with the following libraries:
* tensorflow
* opencv-python
* numpy
* pandas
* scikit-learn
* scikit-image

## Interactive Code Link
The complete interactive workspace can be viewed on Google Colab at:
https://colab.research.google.com/drive/12ddyKLmaQZEFf5DxYrLB9zJ5-roGvBaO?usp=sharing
