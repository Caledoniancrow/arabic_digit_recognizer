import 'dart:typed_data';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:opencv_dart/opencv_dart.dart' as cv;

// Holds one detected digit's bounding box + cropped image
class DetectedDigit {
  final img.Image croppedImage;
  final int x, y, width, height;

  DetectedDigit({
    required this.croppedImage,
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });
}

// NEW: Wraps a prediction with its confidence score
// confidence ranges from 0.0 (no idea) to 1.0 (certain)
class ClassificationResult {
  final int digit;
  final double confidence;
  final DetectedDigit detectedDigit;

  ClassificationResult({
    required this.digit,
    required this.confidence,
    required this.detectedDigit,
  });

  // Convenience getter for the Arabic-Indic symbol
  String get arabicDigit => DigitClassifier.arabicDigits[digit];

  // Confidence tiers used for color-coding bounding boxes
  bool get isHighConfidence   => confidence >= 0.85;
  bool get isMediumConfidence => confidence >= 0.60 && confidence < 0.85;
  bool get isLowConfidence    => confidence < 0.60;

  String get confidencePercent => '${(confidence * 100).round()}%';
}

class DigitClassifier {

  late Interpreter _interpreter;

  // Skip any detection whose best-class probability is below this value
  // Filters out noise regions that the model is uncertain about
  static const double confidenceThreshold = 0.35;

  static const List<String> arabicDigits = [
    '٠','١','٢','٣','٤','٥','٦','٧','٨','٩'
  ];

  Future<void> loadModel() async {
    // Use 4 CPU threads for faster inference on modern phones
    final options = InterpreterOptions()..threads = 4;
    _interpreter = await Interpreter.fromAsset(
      'assets/arabic_digit_model.tflite',
      options: options,
    );
    print('Model loaded successfully (4 threads)');
  }

  // ─────────────────────────────────────────────────────────────────────────
  // SEGMENTATION
  // Returns a list of cropped digit images with their screen positions
  // ─────────────────────────────────────────────────────────────────────────
  List<DetectedDigit> segmentDigits(img.Image fullImage) {

    Uint8List imageBytes = Uint8List.fromList(img.encodePng(fullImage));
    cv.Mat mat = cv.imdecode(imageBytes, cv.IMREAD_COLOR);

    // Resize to fixed width for consistent processing
    int newWidth  = 800;
    int newHeight = (newWidth * mat.rows / mat.cols).round();
    cv.Mat resized = cv.resize(mat, (newWidth, newHeight));

    // ── Step 1: Grayscale ──────────────────────────────────────────────────
    cv.Mat gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY);

    // ── Step 2: Gaussian Blur ─────────────────────────────────────────────
    // Use (5,5) rather than (3,3): slightly more smoothing reduces the
    // tiny speckles that notebook paper texture creates after thresholding.
    cv.Mat blurred = cv.gaussianBlur(gray, (5, 5), 0);

    // NOTE: equalizeHist was intentionally REMOVED here.
    // Test confirmed it increases raw contours from 2212 → 5917 because it
    // amplifies the faint notebook lines to the same intensity as pen ink.
    // Without it, line removal is far more effective.

    // ── Step 3: Adaptive Threshold ────────────────────────────────────────
    // Larger block (21 vs 13) and larger C (8 vs 2) work together on
    // low-contrast photos (dim lighting, blue pen on white paper).
    // Larger block = wider neighbourhood for local mean → more robust to
    // gradual brightness changes across the page.
    // Larger C = higher subtracted constant → only the darkest local pixels
    // (actual ink) become white; faint lines stay black.
    cv.Mat binary = cv.adaptiveThreshold(
      blurred,
      255,
      cv.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv.THRESH_BINARY_INV,
      21, // block size (must be odd)
      8,  // C constant — raised from 2 to suppress faint lines
    );

    // ── Step 4: Remove horizontal notebook lines ──────────────────────────
    // Kernel = 1/5 of image width (160 px).
    // Old: 1/15 (53 px) was too short — many line fragments survived.
    // Confirmed: 53 px kernel leaves 2212 contours; 160 px reduces to 541.
    int hLineLen = resized.cols ~/ 5;
    cv.Mat hKernel = cv.getStructuringElement(cv.MORPH_RECT, (hLineLen, 1));
    cv.Mat hLines  = cv.morphologyEx(binary, cv.MORPH_OPEN, hKernel);
    cv.Mat cleaned = cv.subtract(binary, hLines);

    // ── Step 5: Remove vertical grid lines ────────────────────────────────
    int vLineLen = resized.rows ~/ 15;
    cv.Mat vKernel  = cv.getStructuringElement(cv.MORPH_RECT, (1, vLineLen));
    cv.Mat vLines   = cv.morphologyEx(cleaned, cv.MORPH_OPEN, vKernel);
    cv.Mat cleaned2 = cv.subtract(cleaned, vLines);

    // ── Step 6: Dilate + Morphological Close ──────────────────────────────
    cv.Mat dilateKernel = cv.getStructuringElement(cv.MORPH_RECT, (2, 2));
    cv.Mat dilated = cv.dilate(cleaned2, dilateKernel);

    cv.Mat closeKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5));
    cv.Mat closed = cv.morphologyEx(dilated, cv.MORPH_CLOSE, closeKernel);

    // ── Step 7: Find contours ─────────────────────────────────────────────
    var findResult = cv.findContours(
      closed,
      cv.RETR_EXTERNAL,
      cv.CHAIN_APPROX_SIMPLE,
    );
    cv.VecVecPoint contours = findResult.$1;

    // ── Step 9: Filter contours ───────────────────────────────────────────
    List<cv.Rect> digitRects = [];

    // Edge margin: reject anything within 4% of any image border.
    // Eliminates spiral binding holes, printed corner decorations, and
    // page-number artifacts that cluster right at the image edges.
    int marginX = (resized.cols * 0.04).round();
    int marginY = (resized.rows * 0.04).round();

    for (int i = 0; i < contours.length; i++) {
      cv.Rect rect       = cv.boundingRect(contours[i]);
      double aspectRatio = rect.width / (rect.height + 1);
      double area        = (rect.width * rect.height).toDouble();

      // Reject anything touching the image edges
      bool isInsideMargin = rect.x > marginX &&
                            rect.y > marginY &&
                            (rect.x + rect.width)  < (resized.cols - marginX) &&
                            (rect.y + rect.height) < (resized.rows - marginY);

      // Tighter size thresholds — real handwritten digits are at least
      // 18x20 px after the 800px resize
      bool isWideEnough   = rect.width  > 18;
      bool isTallEnough   = rect.height > 20;
      bool isNotFullWidth = rect.width  < (resized.cols * 0.30);
      bool isNotHorizLine = aspectRatio < 4.0;
      bool isNotTooTall   = (rect.height / (rect.width + 1)) < 7.0;
      bool hasMinArea     = area > 400; // raised from 150

      if (isInsideMargin && isWideEnough   && isTallEnough &&
          isNotFullWidth && isNotHorizLine && isNotTooTall &&
          hasMinArea) {
        digitRects.add(rect);
      }
    }

    // ── Step 10: Non-Maximum Suppression ─────────────────────────────────
    // Lowered IoU threshold 0.30 -> 0.10 so even slightly overlapping
    // duplicate boxes (common with clustered noise) are removed.
    digitRects = _nonMaxSuppression(digitRects, iouThreshold: 0.10);

    // Hard cap: if more than 20 boxes survive something is still wrong.
    // Keep only the 20 largest by area (most likely to be real digits).
    if (digitRects.length > 20) {
      digitRects.sort((a, b) =>
          (b.width * b.height).compareTo(a.width * a.height));
      digitRects = digitRects.sublist(0, 20);
    }

    // Sort left → right (natural reading order)
    digitRects.sort((a, b) => a.x.compareTo(b.x));

    // ── Step 11: Crop each digit ──────────────────────────────────────────
    List<DetectedDigit> detectedDigits = [];
    int    padding = 10;
    double scaleX  = fullImage.width  / 800.0;
    double scaleY  = fullImage.height / newHeight.toDouble();

    for (cv.Rect rect in digitRects) {
      // clamp() replaces the old manual if-checks — cleaner and safer
      int x1 = (rect.x      - padding).clamp(0, closed.cols - 1);
      int y1 = (rect.y      - padding).clamp(0, closed.rows - 1);
      int w  = (rect.width  + padding * 2).clamp(1, closed.cols - x1);
      int h  = (rect.height + padding * 2).clamp(1, closed.rows - y1);

      cv.Rect cropRect = cv.Rect(x1, y1, w, h);
      cv.Mat  cropped  = closed.region(cropRect);

      var encodeResult = cv.imencode('.png', cropped);
      if (encodeResult.$1) {
        img.Image? digitImage = img.decodeImage(encodeResult.$2);
        if (digitImage != null) {
          detectedDigits.add(DetectedDigit(
            croppedImage: digitImage,
            x:      (x1 * scaleX).round(),
            y:      (y1 * scaleY).round(),
            width:  (w  * scaleX).round(),
            height: (h  * scaleY).round(),
          ));
        }
      }
      cropped.dispose();
    }

    // ── Release all OpenCV memory ─────────────────────────────────────────
    mat.dispose();        resized.dispose();
    gray.dispose();       blurred.dispose();    binary.dispose();
    hKernel.dispose();    hLines.dispose();     cleaned.dispose();
    vKernel.dispose();    vLines.dispose();     cleaned2.dispose();
    dilateKernel.dispose(); dilated.dispose();
    closeKernel.dispose(); closed.dispose();

    return detectedDigits;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // NMS — Non-Maximum Suppression (NEW)
  // Removes boxes that overlap too much with a bigger box.
  // Prevents one digit from being counted twice.
  // ─────────────────────────────────────────────────────────────────────────
  List<cv.Rect> _nonMaxSuppression(
    List<cv.Rect> rects, {
    required double iouThreshold,
  }) {
    if (rects.isEmpty) return rects;

    // Larger boxes are preferred → sort by area descending
    rects.sort((a, b) =>
        (b.width * b.height).compareTo(a.width * a.height));

    List<cv.Rect> kept       = [];
    List<bool>    suppressed = List.filled(rects.length, false);

    for (int i = 0; i < rects.length; i++) {
      if (suppressed[i]) continue;
      kept.add(rects[i]);

      for (int j = i + 1; j < rects.length; j++) {
        if (suppressed[j]) continue;
        if (_iou(rects[i], rects[j]) > iouThreshold) {
          suppressed[j] = true; // discard the smaller overlapping box
        }
      }
    }

    return kept;
  }

  // Intersection-over-Union: 0.0 = no overlap, 1.0 = identical boxes
  double _iou(cv.Rect a, cv.Rect b) {
    int left   = a.x > b.x ? a.x : b.x;
    int top    = a.y > b.y ? a.y : b.y;
    int right  = (a.x + a.width)  < (b.x + b.width)  ? (a.x + a.width)  : (b.x + b.width);
    int bottom = (a.y + a.height) < (b.y + b.height) ? (a.y + a.height) : (b.y + b.height);

    if (right <= left || bottom <= top) return 0.0;

    double interArea = ((right  - left) * (bottom - top)).toDouble();
    double aArea     = (a.width * a.height).toDouble();
    double bArea     = (b.width * b.height).toDouble();
    double unionArea = aArea + bArea - interArea;

    return unionArea > 0 ? interArea / unionArea : 0.0;
  }

  // ─────────────────────────────────────────────────────────────────────────
  // CLASSIFICATION — returns digit + confidence (NEW primary method)
  // ─────────────────────────────────────────────────────────────────────────
  Future<ClassificationResult> classifyWithConfidence(
    DetectedDigit detectedDigit,
  ) async {
    img.Image digitImage = detectedDigit.croppedImage;

    // Resize to 28×28 pixels (the model's expected input size)
    img.Image resized   = img.copyResize(digitImage, width: 28, height: 28);
    img.Image grayscale = img.grayscale(resized);

    // ── FIX 1: build input as [1, 28, 28, 1] ──────────────────────────────
    // The TFLite model was trained with Input(shape=(28, 28, 1)).
    // Its internal tensor expects [batch=1, height=28, width=28, channels=1].
    //
    // The previous code sent [inputList] — a flat [1, 784] shape — which is
    // completely wrong. The model received scrambled data, produced near-zero
    // probabilities for every class, so nothing ever passed the threshold.
    //
    // Correct structure: a list of 1 image → 28 rows → 28 pixels → [value].
    // The innermost [value] wrapping is the channel dimension (grayscale = 1).
    var input = List.generate(1, (_) =>
      List.generate(28, (row) =>
        List.generate(28, (col) {
          img.Pixel pixel = grayscale.getPixel(col, row);
          return [pixel.r.toDouble() / 255.0];
        })
      )
    );

    var output = List.filled(10, 0.0).reshape([1, 10]);
    _interpreter.run(input, output);

    // ── FIX 2: use model output directly — do NOT apply softmax again ──────
    // The model's last layer is Dense(10, activation='softmax').
    // Confirmed via TFLite inspection: outputs already sum to 1.0.
    //
    // Applying softmax a second time takes a peaked distribution like
    // [0.02, 0.91, 0.01, ...] and flattens it to ~[0.10, 0.10, 0.10, ...]
    // because softmax(already_uniform) ≈ uniform. Every digit looked equally
    // likely → confidence ~10% for all → nothing passed the 35% threshold.
    List<double> probs = List<double>.from(output[0]);

    int    predictedDigit = 0;
    double highestProb    = 0.0;

    for (int i = 0; i < probs.length; i++) {
      if (probs[i] > highestProb) {
        highestProb    = probs[i];
        predictedDigit = i;
      }
    }

    return ClassificationResult(
      digit:         predictedDigit,
      confidence:    highestProb,
      detectedDigit: detectedDigit,
    );
  }

  // Kept for backward compatibility
  Future<int> classifyDigit(img.Image digitImage) async {
    final fakeDetected = DetectedDigit(
      croppedImage: digitImage,
      x: 0, y: 0, width: 28, height: 28,
    );
    final result = await classifyWithConfidence(fakeDetected);
    return result.digit;
  }

  void dispose() {
    _interpreter.close();
  }
}