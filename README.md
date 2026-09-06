# CIFAR-10 Image Classification with CNNs and ResNet18

A PyTorch-based image classification project on the CIFAR-10 dataset. 
The project compares a custom CNN with different regularization techniques 
and a pretrained ResNet18 using transfer learning.

## Complete Pipeline :

- Dataset preparation and visualization
- CNN architecture design
- Training with Cross-Entropy Loss and Adam optimizer
- Batch Normalization
- Dropout
- Data augmentation
- Transfer learning with ResNet18
- Model evaluation using confusion matrices and per-class accuracy

## Dataset

CIFAR-10 contains 60,000 RGB images of size 32×32 across 10 classes.

- 50,000 training images
- 10,000 test images
- 10 classes
- 32×32 RGB images

Classes:

`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`

## Experiments

| Model / Technique | Test Accuracy |
| Basic CNN | 67.24% |
| CNN + Batch Normalization | 67.78% |
| CNN + Dropout | 72.29% |
| CNN + Data Augmentation | 64.43% |
| ResNet18 Transfer Learning | 80.54% |

The pretrained ResNet18 achieved the best test accuracy of **80.54%**.

## ResNet18 Transfer Learning

A pretrained ResNet18 model was used as a feature extractor.

The pretrained convolutional layers were frozen and the final fully-connected layer was replaced with a 10-class classifier for CIFAR-10.

ImageNet normalization was applied to match the preprocessing used during ResNet18 pretraining.

## Results

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

The confusion matrix shows the class-wise prediction performance of the final ResNet18 model.

The model performs particularly well on automobiles, while cats and birds are more difficult to classify.

## Project Structure

```text
cifar10-image-classification/
│
├── data/
├── models/
│   ├── cnn.py
│   └── ResNet.py
│
├── src/
│   ├── dataset.py
│   ├── dataloader.py
│   ├── train.py
│   ├── evaluation.py
│   └── results.py
│
├── results/
│   └── confusion_matrix.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore