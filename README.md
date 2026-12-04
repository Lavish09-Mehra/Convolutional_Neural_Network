# Handwritten Digit Recognition with CNNs

A deep learning project that classifies handwritten digits (0–9) from the **MNIST** dataset. The notebook builds and compares three models — a **Perceptron**, a fully-connected **ANN**, and a **CNN** — to show how convolutional layers improve image classification.

![Model predictions side by side](predictions.png)

## Results

| Model | Architecture | Validation Accuracy |
|-------|--------------|---------------------|
| Perceptron | Flatten → Dense(10, softmax) | **92.6%** |
| ANN | Flatten → Dense(300) → Dense(100) → Dense(64) → Dense(10) | **97.7%** |
| CNN | Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Dense(64) → Dropout(0.5) → Dense(10) | **98.9%** |

The CNN achieves the best accuracy because convolutional layers learn local spatial features (edges, curves, strokes), which the fully-connected models cannot capture as effectively.

## Dataset

- **Source:** [Kaggle — MNIST Deep Neural Network](https://www.kaggle.com/code/prashant111/mnist-deep-neural-network-with-keras)
- **`train.csv`** — 42,000 labeled images (28×28 grayscale pixels + `label`)
- **`test.csv`** — 28,000 unlabeled images for prediction
- **Classes:** 10 (digits 0–9)
- **Preprocessing:** pixel values scaled to `[0, 1]`, labels one-hot encoded, 80/20 stratified train–validation split

## Project Structure

```
CNN/
├── CNN (1).ipynb      # Notebook: EDA, preprocessing, model training & comparison
├── predictions.png    # Side-by-side prediction comparison figure
├── train.csv          # Labeled training data (42k rows)
├── test.csv           # Unlabeled test data (28k rows)
└── README.md
```

## Workflow

1. **Load data** with pandas and inspect shape, nulls, and label distribution.
2. **Clean** — drop the single row containing missing values.
3. **Preprocess** — split features/labels, scale pixels by `1/255`, one-hot encode labels, reshape for CNN input `(28, 28, 1)`.
4. **Train three models** with early stopping on `val_loss` (patience = 3).
5. **Compare** training/validation accuracy & loss curves and predictions on sample images.

## Model Architectures

**Perceptron** — a single dense layer with softmax; a linear baseline.

**ANN** — three hidden ReLU layers (300 → 100 → 64) followed by softmax.

**CNN**

```python
Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax"),
])
```

Compiled with the Adam optimizer and categorical cross-entropy loss.

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/Lavish09-Mehra/Convolutional_Neural_Network.git
cd Convolutional_Neural_Network

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the notebook
jupyter notebook "CNN (1).ipynb"
```

> **Note:** `train.csv` and `test.csv` are included, but can also be downloaded from the Kaggle competition page.

## Requirements

- Python 3.9+
- TensorFlow / Keras
- NumPy, pandas, scikit-learn, matplotlib, seaborn
- Jupyter Notebook

## License

This project is released for educational purposes. The dataset is provided by Kaggle under its competition terms.
