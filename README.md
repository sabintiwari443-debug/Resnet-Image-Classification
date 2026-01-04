# Image Classification using ResNet-18

## Task Description

This task demonstrates the use of **ResNet-18** for image classification using PyTorch. It consists of two parts:

1. **Training a ResNet-18 model on CIFAR-10 using transfer learning**
2. **Using a pretrained ResNet-18 (ImageNet) model in a Streamlit app for image classification**

---

## Part 1: CIFAR-10 Transfer Learning

### Objective

To train a ResNet-18 model on the CIFAR-10 dataset using transfer learning.

### Key Points

* Dataset: CIFAR-10 (10 classes)
* Pretrained model: ResNet-18 (ImageNet weights)
* Images resized to 224×224
* Early layers frozen
* Final layer modified for 10 classes

### Output

* Trained model saved as:

```
resnet18_cifar10.pth
```

### How to Run

```bash
pip install torch torchvision
python train.py
```

---

## Part 2: ImageNet Image Classification (Streamlit App)

### Objective

To classify real-world images using a pretrained ResNet-18 ImageNet model.

### Key Points

* No training required
* Accepts JPG / PNG images
* Displays predicted class and confidence

### How to Run

```bash
pip install streamlit torch torchvision pillow requests
streamlit run app.py
```

---

## Notes

* CIFAR-10 images may appear blurry due to resizing (32×32 → 224×224).
* The CIFAR-10 model should not be used for real-world images.
* The ImageNet model is suitable for real-world object classification.

---

## Conclusion

This task demonstrates basic concepts of:

* Transfer learning
* Image classification using CNNs
* Model deployment using Streamlit

---

## Submitted By

**Sabin Tiwari**

sabintiwari443@gmail.com
