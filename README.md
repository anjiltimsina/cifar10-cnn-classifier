# CIFAR-10 Image Classifier (CNN)

A small convolutional neural network, built and trained from scratch in TensorFlow/Keras, that sorts photos into 10 classes: plane, car, bird, cat, deer, dog, frog, horse, ship and truck. I also tried the trained model on frames from a video.

## Result

| | Accuracy | Loss |
|---|---|---|
| Training images (last epoch) | 71.3% | 0.810 |
| **Held-out images** | **65.3%** | 1.021 |

Random guessing would score about 10%.

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 32×32 color photos. I trained on the first 20,000 training images and scored on the first 4,000 test images. Pixel values are scaled to 0–1.

## Model

```
32×32×3 image
→ Conv 32 (3×3, ReLU) → MaxPool
→ Conv 64 (3×3, ReLU) → MaxPool
→ Conv 64 (3×3, ReLU)
→ Flatten → Dense 64 (ReLU) → Dense 10 (softmax)
```

Trained for 10 epochs with Adam and cross-entropy loss.

## Trying it on video

I saved a frame every 2 seconds from a car video, resized each one to 32×32 and classified it. The model said "car" for 3 of the 9 frames. The others came out as plane, ship, cat and deer.

This shows the gap between a test score and real footage: a full video frame squeezed to 32×32 looks very different from a CIFAR-10 photo.

## Limitations and next steps

- Only 20,000 of the 50,000 training images were used.
- The same 4,000 images were used to follow training and to report the final score.
- Next: train on all the data, add data augmentation and dropout, and crop the object before classifying video frames.

## Run it

Open `cifar10_cnn_classifier.ipynb` in Google Colab. CIFAR-10 downloads by itself.

1. In the first cell, delete the line `from sklearn.preprocessing import OneHotEncoding`. It is not used and causes an error.
2. The trained model is saved to your Google Drive.
3. The image and video cells need your own files. `boomboom.jpg` and `car_video.mp4` are not in this repo.

**Built with:** Python, TensorFlow/Keras, OpenCV, NumPy, Matplotlib
