# Image Classification with Convolutional Neural Networks

This project implements convolutional neural networks (CNNs) in PyTorch for image classification on two benchmark datasets: **Fashion-MNIST** and **CIFAR-100**. The goal is to explore how model capacity, dataset complexity, and architectural choices affect training behaviour, generalization, and accuracy.

The notebook trains lightweight CNN architectures, evaluates performance using accuracy and loss curves, and analyzes the limitations of shallow networks when scaling to more complex image datasets.

## Features

- CNN implementation using PyTorch
- Image classification on:
  - Fashion-MNIST (10 classes, grayscale)
  - CIFAR-100 (100 classes, RGB)
- Training with stochastic gradient descent (SGD)
- Train / validation splits for generalization analysis
- Visualization of:
  - Training loss
  - Validation loss
  - Convergence behavior
- Comparative analysis of dataset difficulty and model capacity
- Architectural adaptation from grayscale to RGB inputs

## Model Architecture

The core architecture consists of:

- Convolutional layers with ReLU activations
- Max pooling layers for spatial downsampling
- Fully connected classification head
- Cross-entropy loss for multi-class classification
- SGD optimizer

The same architecture is reused across both datasets with minimal modifications:
- Input channels adapted for grayscale vs RGB images
- Output layer size adjusted for the number of classes

## Datasets

### Fashion-MNIST
- 28×28 grayscale images of clothing items  
- 10 classes  
- 60,000 training images, 10,000 test images  

Dataset source:  
https://github.com/zalandoresearch/fashion-mnist

Paper:  
https://arxiv.org/abs/1708.07747

### CIFAR-100
- 32×32 RGB images  
- 100 object categories  

Dataset source:  
https://www.cs.toronto.edu/~kriz/cifar.html

The datasets are downloaded automatically through torchvision

## Experiments

The notebook explores:
- Training behavior on a small-scale dataset (Fashion-MNIST)
- Scaling challenges when moving to a more complex dataset (CIFAR-100)
- Effects of dataset size, class count, and input dimensionality
- Convergence speed and stability
- Generalization gaps between training and validation
- Limitations of shallow CNN architectures compared to deeper models (e.g., ResNet)

## Observations

CIFAR-100 introduces significantly higher visual complexity and class granularity compared to Fashion-MNIST. The shallow CNN architecture converges more slowly and exhibits lower final accuracy, highlighting capacity limitations when scaling to more complex datasets.
