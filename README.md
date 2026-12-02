# Digit Recognition CNN

A convolutional neural network that classifies handwritten digits (0-9) from the [MNIST](http://yann.lecun.com/exdb/mnist/) dataset, built with TensorFlow/Keras.

## What it does

`mnist_cnn.py` loads MNIST, preprocesses it, trains the CNN, evaluates it on the held-out test set, plots a confusion matrix, and predicts a single sample image.

### Preprocessing
- Pixel values normalized from 0-255 to 0-1
- Images reshaped to `(28, 28, 1)` for the convolutional layers
- Labels one-hot encoded (10 classes)

### Model

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Conv2D | 64 filters, 3x3, ReLU |
| MaxPooling2D | 2x2 |
| Flatten | |
| Dense | 128 units, ReLU |
| Dense | 10 units, softmax |

### Training
- Optimizer: Adam
- Loss: categorical cross-entropy
- 5 epochs, batch size 64, 10% of the training data held out for validation

## Results

**Test accuracy: 98.92%** on the 10,000-image MNIST test set (9,892 correct) after 5 epochs. Results vary slightly between runs because weights are initialized randomly.

![Confusion matrix](confusion_matrix.png)

The most common confusions in this run were 3 predicted as 5 (11 cases) and 9 predicted as 4 (10 cases).

## Run it

```bash
git clone https://github.com/dhruvidronawat1-bot/digit-recognition-cnn.git
cd digit-recognition-cnn
pip install -r requirements.txt
python mnist_cnn.py
```

MNIST is downloaded automatically by Keras on the first run.

## Possible improvements

- Data augmentation (small rotations and shifts)
- Dropout and early stopping
- Hyperparameter tuning and comparison with other architectures
- Saving the trained model and adding a small demo that predicts from a user-drawn digit

## Tech

Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, Seaborn
