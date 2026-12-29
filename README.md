# CNN_project
# Image Classification using CNN (CIFAR-10)

A Convolutional Neural Network that classifies colour images into 10 categories, with experiments comparing common training techniques.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour images (32x32), with 50,000 for training and 10,000 for testing. It is downloaded automatically on the first run.

Classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

## Tools

Python, TensorFlow / Keras, NumPy, Matplotlib

## Model

Conv2D (32, 64, 128 filters) → ReLU → MaxPooling, followed by Flatten → Dense(128) → Dense(10, softmax).
Optimizer: Adam. Loss: sparse categorical cross-entropy. Batch size: 64.

## Experiments

| Experiment | CNN layers | Batch Norm | Dropout | Augmentation |
|---|---|---|---|---|
| Baseline | 2 | No | No | No |
| BatchNorm | 2 | Yes | No | No |
| Dropout | 2 | No | Yes | No |
| Augmentation | 2 | No | No | Yes |
| 1 CNN layer | 1 | No | No | No |
| 3 CNN layers | 3 | No | No | No |
| All combined | 3 | Yes | Yes | Yes |

Early stopping (patience = 5) is set for all experiments. It only takes effect when training for more than 5 epochs.

## How to run

```bash
pip install tensorflow numpy matplotlib
python cnn_project.py
```

Change `EPOCHS` in the script to train longer.

## Results

| Experiment | Test accuracy |
|---|---|
| Baseline | add your result |
| BatchNorm | add your result |
| Dropout | add your result |
| Augmentation | add your result |
| 1 CNN layer | add your result |
| 3 CNN layers | add your result |
| All combined | add your result |

**Best model:** add your result

## Output

The script prints the accuracy of each experiment and shows an accuracy comparison chart, training curves, a confusion matrix and sample predictions.

## Author

Sanjai, B.Tech Information Technology, Thangavelu Engineering College
