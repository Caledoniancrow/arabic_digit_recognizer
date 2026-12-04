# Arabic-Indic Handwritten Digit Recognizer

An Android app that reads handwritten Arabic-Indic digits (٠ to ٩) from the phone camera, entirely on the device, with no internet connection. Individual project for my Machine Learning course, May 2026.

## Results

| Test | Result |
|---|---|
| AHDD test set: 10,000 images by writers not seen in training | 98.54% correct |
| Live camera, one sheet of lined paper (below) | 8 of 10 digits found, 4 of them read correctly |

<p align="center">
  <img src="docs/live-test-lined-paper.jpg" width="300" alt="The app on lined paper: boxes around 8 of 10 handwritten digits, 4 of them read correctly">
</p>

| Written | ٠ | ١ | ٢ | ٣ | ٤ | ٥ | ٦ | ٧ | ٨ | ٩ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Read as | missed | missed | ٢ ✓ | ٣ ✓ | ٩ ✗ | ٥ ✓ | ٤ ✗ | ٧ ✓ | ٢ ✗ | ٢ ✗ |
| Confidence | | | 52% | 76% | 38% | 96% | 99% | 64% | 52% | 79% |

### What the live test shows

The model does well on clean benchmark images, but a phone photo of handwriting is different, and the app's own processing adds differences of its own.

- **Two digits never reach the model.** To skip specks of noise, the app keeps only shapes wider than 18 px, with an area over 400 px² and no more than 7 times taller than they are wide (measured after resizing the photo to 800 px wide). ٠ is a small dot and ١ a thin vertical stroke, so both are thrown away.
- **The errors repeat.** An earlier test on lined paper also read ٦ as ٤ and ٨ as ٢, which points to a systematic difference between the app's digit images and the training images. One known difference: AHDD fits each digit into a 20×20 box and keeps its proportions, while the app resizes each crop to 28×28 without keeping them, so tall, narrow digits come out wider than they were written.
- **Confidence is not correctness.** The ٦ was read as ٤ with 99% confidence. On images unlike its training data, a model can be wrong and still very sure, so a green box can mislead the user.

## Next steps

- [ ] Measure live accuracy properly: 100 handwritten digits on plain and lined paper, by several writers, counting the digits found and the digits read correctly
- [ ] Prepare each crop the way AHDD was made: keep its proportions, fit it in a 20×20 box and center it in 28×28
- [ ] Change the noise filters so they keep ٠ and ١
- [ ] Fine-tune the model on labeled digits from real phone photos
- [ ] Show the digit string under the photo in the same order as on the paper (it currently appears reversed)
- [ ] Let users correct a misread digit with a tap

## How it works

1. **Finding the digits (OpenCV).** The photo is resized to 800 px wide, converted to grayscale, blurred and turned into black and white with adaptive thresholding. Ruled lines and grid lines are removed with morphological opening, and dilation and closing join broken strokes. Contours are then filtered by size, shape and distance from the image edges, and non-maximum suppression removes duplicate boxes.
2. **Reading each digit.** Each digit is cropped with a 10 px margin, resized to 28×28 and passed to the model. Results below 35% confidence are dropped as noise.
3. **The model.** A multilayer perceptron (two hidden layers of 128 and 64 units) trained on the 70,000-image AHDD dataset. The course allowed an MLP, SVM or logistic regression, but not CNNs. Dropout (0.2) and data augmentation (rotation ±15°, zoom 10%, shifts 10%) together raised test accuracy from 98.20% to 98.54% and cut test loss by 48.5%.
4. **On the phone.** The Keras model is converted to TensorFlow Lite (429 KB) and runs offline on 4 CPU threads. Each digit gets a box colored by the model's confidence: green at 85% or more, orange from 60% to 84%, red below 60%.

## Report

[Project report (PDF, 18 pages)](docs/report.pdf): the course report from May 2026, with the training curves, confusion matrices and per-digit accuracy. It describes the app as it was then; the preprocessing has changed since, and this README describes the current code.

## Code

- `lib/classifier.dart`: finding the digits (OpenCV) and running the model
- `lib/home_screen.dart`: camera, result boxes and confidence cards
- `assets/arabic_digit_model.tflite`: the trained model

## Run it

You need the Flutter SDK and an Android phone with USB debugging turned on.

```bash
flutter pub get
flutter run
```

<!-- Optional: build an APK with `flutter build apk --release` and attach it to a GitHub Release, so people can try the app without building it. -->

## Training

<!-- Add the training notebook (for example notebooks/train_mlp.ipynb) and say how to run it. -->

## Built with

Python · TensorFlow/Keras · TensorFlow Lite · OpenCV · Flutter (Dart)
