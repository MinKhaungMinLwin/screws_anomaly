# MVTec Screw Anomaly Detection

This project implements a Transfer Learning pipeline (ResNet18) to detect anomalies in the MVTec Screws dataset. It addresses the challenges of small data regimes (~300 samples) and high class imbalance through weighted loss functions, robust augmentation, and dropout regularization.

## Project Structure

source-code-ai/
├── data/                  # Dataset (created after running download script)
├── xai_results/           # Output folder for Heatmaps (Explainable AI)
├── src/
│   ├── __init__.py
│   ├── dataset.py         # Custom Dataset class & Augmentation logic
│   ├── train.py           # Training loop with Weighted Loss & Scheduler
│   ├── evaluate.py        # Inference on unlabeled test data
│   └── explain.py         # Grad-CAM implementation
├── download_data.py       # Script to fetch dataset
├── requirements.txt       # Python dependencies
└── README.md              # Documentation



## 1. Environment Setup
It is highly recommended to run this project in a clean virtual environment to avoid dependency conflicts.

Step 1: Create Virtual Environment
On Linux / MacOS:
### Create the environment named 'venv'
```bash
"python3 -m venv venv"
```

### Activate the environment
```bash
"source venv/bin/activate"
```


Step 2: Install Dependencies
### With the environment activated, install the required libraries:
```bash
python3 -m pip install -r requirement.txt
```


## 2. Data Preparation
### Run the download script to fetch and extract the MVTec Screws dataset.
```bash
"python download_data.py"
```


## 3. Training the Model
### To train the ResNet18 model from scratch (using Transfer Learning weights):
```bash
"python -m src.train"
```

* Process: This script fine-tunes a Pre-trained ResNet18. It uses a Class Weight of 2.5 to handle imbalance and optimizes for F1-Score.
* Output: Saves the best performing model weights to screw_classifier.pth.
* Metrics: Prints validation Precision, Recall, and F1-Score after training.

* I have excluded the finished trained model file in this folder because of the file size. Please download in this drive link for the model.
"[screw_classifier.pth](https://drive.google.com/file/d/1pA_8nmREhjyQocc3PEvWJorShmmRCa8X/view?usp=sharing)"


## 4. Evaluation (Test Set)
To generate predictions on the unlabeled test/ folder:
```bash
"python -m src.evaluate"
```
* Process: Loads screw_classifier.pth and runs inference on all images in the test set.
* Output: Generates a file named test_predictions.csv containing filenames, predicted class (Good/Bad), and confidence scores.

## Explainable AI (XAI)
To visualize why the model made a decision:
```bash
"python -m src.explain"
```
* Process: Uses Grad-CAM (Gradient-weighted Class Activation Mapping) to generate heatmaps for a sample of defective images.
* Output: Saves visualization images to the xai_results/ folder. Red areas indicate where the model is looking (e.g., scratches, manipulated threads).


## Summary of Results
Model: ResNet18 (Pre-trained) with Dropout (0.5).
Loss: Weighted Cross-Entropy.
Performance: Achieved ~92% Accuracy with >75% Precision on Anomalies.
