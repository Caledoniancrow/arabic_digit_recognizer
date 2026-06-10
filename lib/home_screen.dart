import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;
import 'classifier.dart';

class HomeScreen extends StatefulWidget {
  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> with TickerProviderStateMixin {

  double imageWidth  = 1.0;
  double imageHeight = 1.0;
  bool   isFlashOn   = false;

  DigitClassifier classifier = DigitClassifier();
  CameraController? cameraController;

  // NEW: Store full ClassificationResult instead of just int
  // Each result contains the digit, confidence score, and bounding box
  List<ClassificationResult> classificationResults = [];

  File? capturedImage;
  bool  isProcessing  = false;
  bool  isCameraReady = false;
  bool  photoTaken    = false;

  // NEW: Animation controller for the scanning line effect
  late AnimationController _scanAnimController;
  late Animation<double>   _scanAnimation;

  @override
  void initState() {
    super.initState();

    // Set up the animated scanning line shown while processing
    _scanAnimController = AnimationController(
      vsync: this,
      duration: Duration(milliseconds: 1500),
    )..repeat(reverse: true);

    _scanAnimation = Tween<double>(begin: 0.0, end: 1.0).animate(
      CurvedAnimation(parent: _scanAnimController, curve: Curves.easeInOut),
    );

    setupCamera();
    classifier.loadModel();
  }

  Future<void> setupCamera() async {
    List<CameraDescription> cameras = await availableCameras();

    cameraController = CameraController(
      cameras[0],
      ResolutionPreset.high,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );

    await cameraController!.initialize();
    await cameraController!.setFocusMode(FocusMode.auto);
    await cameraController!.setExposureMode(ExposureMode.auto);

    setState(() => isCameraReady = true);
  }

  Future<void> takePhotoAndClassify() async {
    if (!isCameraReady || isProcessing) return;

    setState(() {
      isProcessing         = true;
      classificationResults = [];
      photoTaken           = false;
    });

    // Lock focus so the image doesn't blur right as we shoot
    await cameraController!.setFocusMode(FocusMode.locked);
    await Future.delayed(Duration(milliseconds: 500));

    XFile photoFile = await cameraController!.takePicture();

    await cameraController!.setFocusMode(FocusMode.auto);

    File          imageFile  = File(photoFile.path);
    List<int>     imageBytes = await imageFile.readAsBytes();
    img.Image?    fullImage  = img.decodeImage(Uint8List.fromList(imageBytes));

    if (fullImage != null) {
      imageWidth  = fullImage.width.toDouble();
      imageHeight = fullImage.height.toDouble();

      // Get bounding boxes for each detected digit region
      List<DetectedDigit> detected = classifier.segmentDigits(fullImage);

      // NEW: Classify each digit AND get its confidence score
      List<ClassificationResult> results = [];
      for (DetectedDigit digit in detected) {
        ClassificationResult result =
            await classifier.classifyWithConfidence(digit);

        // NEW: Filter out low-confidence detections entirely
        // A result below the threshold is more likely noise than a real digit
        if (result.confidence >= DigitClassifier.confidenceThreshold) {
          results.add(result);
        }
      }

      setState(() {
        classificationResults = results;
        capturedImage         = imageFile;
        photoTaken            = true;
        isProcessing          = false;
      });
    } else {
      setState(() => isProcessing = false);
    }
  }

  void resetCamera() {
    setState(() {
      classificationResults = [];
      capturedImage         = null;
      photoTaken            = false;
      isProcessing          = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.grey[100],
      appBar: AppBar(
        title: Text(
          'Arabic Digit Recognizer',
          style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold),
        ),
        backgroundColor: Colors.blue[800],
        centerTitle: true,
        // NEW: Show total detected count in the app bar when results are ready
        actions: [
          if (classificationResults.isNotEmpty)
            Padding(
              padding: EdgeInsets.only(right: 12),
              child: Center(
                child: Container(
                  padding: EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                  decoration: BoxDecoration(
                    color: Colors.white24,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Text(
                    '${classificationResults.length} found',
                    style: TextStyle(color: Colors.white, fontSize: 13),
                  ),
                ),
              ),
            ),
        ],
      ),
      body: Column(
        children: [
          Expanded(flex: 3, child: buildTopSection()),
          Expanded(flex: 2, child: buildResultsSection()),
        ],
      ),
      floatingActionButton: buildActionButton(),
      floatingActionButtonLocation: FloatingActionButtonLocation.centerFloat,
    );
  }

  Widget buildTopSection() {
    if (photoTaken && capturedImage != null) {
      return Stack(
        children: [
          // Captured photo fills the area
          Container(
            width: double.infinity,
            child: Image.file(capturedImage!, fit: BoxFit.cover),
          ),

          // NEW: Draw confidence-colored bounding boxes
          Positioned.fill(
            child: CustomPaint(
              painter: BoundingBoxPainter(
                results:   classificationResults,
                imageSize: Size(imageWidth, imageHeight),
              ),
            ),
          ),

          // Retake button
          Positioned(
            top: 10, right: 10,
            child: ElevatedButton.icon(
              onPressed: resetCamera,
              icon:  Icon(Icons.refresh),
              label: Text('Retake'),
              style: ElevatedButton.styleFrom(
                backgroundColor: Colors.blue[800],
                foregroundColor: Colors.white,
              ),
            ),
          ),

          // NEW: Confidence legend (top-left corner)
          Positioned(
            top: 10, left: 10,
            child: buildConfidenceLegend(),
          ),
        ],
      );
    }

    if (isProcessing) {
      // NEW: Animated scanning overlay while processing
      return Stack(
        children: [
          if (capturedImage != null)
            Container(
              width: double.infinity,
              child: Image.file(capturedImage!, fit: BoxFit.cover),
            )
          else
            Container(color: Colors.black),

          // Dark overlay
          Container(color: Colors.black45),

          // Animated scan line
          AnimatedBuilder(
            animation: _scanAnimation,
            builder: (context, child) {
              return Positioned(
                top: MediaQuery.of(context).size.height * 0.45 *
                     _scanAnimation.value,
                left: 0, right: 0,
                child: Container(
                  height: 2,
                  color: Colors.blue[300]!.withOpacity(0.8),
                ),
              );
            },
          ),

          Center(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                CircularProgressIndicator(
                  color: Colors.blue[300],
                  strokeWidth: 2,
                ),
                SizedBox(height: 16),
                Text(
                  'Analyzing digits...',
                  style: TextStyle(color: Colors.white, fontSize: 16),
                ),
              ],
            ),
          ),
        ],
      );
    }

    if (!isCameraReady) {
      return Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 16),
            Text('Starting camera...'),
          ],
        ),
      );
    }

    return CameraPreview(cameraController!);
  }

  // NEW: Color-coded legend explaining what the box colors mean
  Widget buildConfidenceLegend() {
    return Container(
      padding: EdgeInsets.symmetric(horizontal: 10, vertical: 7),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(8),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          _legendItem(Colors.green,  'High (≥85%)'),
          SizedBox(height: 4),
          _legendItem(Colors.orange, 'Medium (60-84%)'),
          SizedBox(height: 4),
          _legendItem(Colors.red,    'Low (<60%)'),
        ],
      ),
    );
  }

  Widget _legendItem(Color color, String label) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(width: 12, height: 12,
          decoration: BoxDecoration(
            color: color,
            borderRadius: BorderRadius.circular(3),
          ),
        ),
        SizedBox(width: 6),
        Text(label,
          style: TextStyle(color: Colors.white, fontSize: 11)),
      ],
    );
  }

  Widget buildResultsSection() {
    return Container(
      width: double.infinity,
      padding: EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.only(
          topLeft:  Radius.circular(24),
          topRight: Radius.circular(24),
        ),
        boxShadow: [
          BoxShadow(color: Colors.black12, blurRadius: 10),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Text(
            'Detected Digits',
            style: TextStyle(
              fontSize: 16,
              color: Colors.grey[600],
              fontWeight: FontWeight.w500,
            ),
          ),
          SizedBox(height: 16),

          if (isProcessing)
            Column(children: [
              CircularProgressIndicator(color: Colors.blue[800]),
              SizedBox(height: 12),
              Text('Scanning digits...', style: TextStyle(color: Colors.grey)),
            ])

          else if (classificationResults.isNotEmpty)
            Expanded(child: buildResultCards())

          else
            Column(children: [
              Icon(Icons.camera_alt_outlined, size: 40, color: Colors.grey[400]),
              SizedBox(height: 8),
              Text(
                'Point the camera at handwritten Arabic digits\nand press the button below',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.grey, fontSize: 14),
              ),
            ]),
        ],
      ),
    );
  }

  // NEW: Shows each digit as a card with its confidence score
  Widget buildResultCards() {
    return Column(
      children: [
        // Large Arabic digit string at the top (scrollable)
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Text(
            classificationResults
                .map((r) => r.arabicDigit)
                .join(' '),
            style: TextStyle(
              fontSize: 42,
              fontWeight: FontWeight.bold,
              color: Colors.blue[800],
              letterSpacing: 8,
            ),
          ),
        ),
        SizedBox(height: 12),

        // Individual confidence cards (scrollable row)
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            children: classificationResults.map((result) {
              Color cardColor = result.isHighConfidence
                  ? Colors.green
                  : result.isMediumConfidence
                      ? Colors.orange
                      : Colors.red;

              return Container(
                margin: EdgeInsets.only(right: 10),
                padding: EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                decoration: BoxDecoration(
                  color: cardColor.withOpacity(0.1),
                  border: Border.all(color: cardColor.withOpacity(0.4)),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Column(
                  children: [
                    Text(
                      result.arabicDigit,
                      style: TextStyle(
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                        color: Colors.blue[800],
                      ),
                    ),
                    SizedBox(height: 2),
                    Text(
                      result.confidencePercent,
                      style: TextStyle(
                        fontSize: 12,
                        color: cardColor,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ],
                ),
              );
            }).toList(),
          ),
        ),
      ],
    );
  }

  Future<void> toggleFlash() async {
    if (!isCameraReady) return;
    setState(() => isFlashOn = !isFlashOn);
    await cameraController!.setFlashMode(
      isFlashOn ? FlashMode.torch : FlashMode.off,
    );
  }

  Widget buildActionButton() {
    if (photoTaken) return SizedBox();
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        FloatingActionButton(
          heroTag: 'flash',
          onPressed: toggleFlash,
          backgroundColor: isFlashOn ? Colors.yellow[700] : Colors.grey[700],
          mini: true,
          child: Icon(
            isFlashOn ? Icons.flash_on : Icons.flash_off,
            color: Colors.white,
          ),
        ),
        SizedBox(height: 12),
        FloatingActionButton.extended(
          heroTag: 'scan',
          onPressed: isProcessing ? null : takePhotoAndClassify,
          backgroundColor: isProcessing ? Colors.grey : Colors.blue[800],
          icon:  Icon(Icons.document_scanner, color: Colors.white),
          label: Text(
            isProcessing ? 'Processing...' : 'Scan Digits',
            style: TextStyle(color: Colors.white),
          ),
        ),
      ],
    );
  }

  @override
  void dispose() {
    _scanAnimController.dispose();
    cameraController?.dispose();
    classifier.dispose();
    super.dispose();
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// BOUNDING BOX PAINTER
// Draws colored rectangles around each detected digit.
// Color = confidence tier: green (high), orange (medium), red (low)
// ─────────────────────────────────────────────────────────────────────────────
class BoundingBoxPainter extends CustomPainter {

  final List<ClassificationResult> results;
  final Size imageSize;

  BoundingBoxPainter({required this.results, required this.imageSize});

  @override
  void paint(Canvas canvas, Size size) {

    // Compute the BoxFit.cover scale and centering offset
    double scaleX  = size.width  / imageSize.width;
    double scaleY  = size.height / imageSize.height;
    double scale   = scaleX > scaleY ? scaleX : scaleY;
    double offsetX = (size.width  - imageSize.width  * scale) / 2;
    double offsetY = (size.height - imageSize.height * scale) / 2;

    for (ClassificationResult result in results) {
      // NEW: Pick color based on confidence tier
      Color boxColor = result.isHighConfidence
          ? Colors.green
          : result.isMediumConfidence
              ? Colors.orange
              : Colors.red;

      Paint boxPaint = Paint()
        ..color       = boxColor
        ..style       = PaintingStyle.stroke
        ..strokeWidth = 3.0;

      DetectedDigit digit = result.detectedDigit;

      double left   = digit.x              * scale + offsetX;
      double top    = digit.y              * scale + offsetY;
      double right  = (digit.x + digit.width)  * scale + offsetX;
      double bottom = (digit.y + digit.height) * scale + offsetY;

      // Draw colored rectangle
      canvas.drawRect(Rect.fromLTRB(left, top, right, bottom), boxPaint);

      // NEW: Label background slightly wider to fit "٣ 97%"
      Paint labelBg = Paint()
        ..color = boxColor
        ..style = PaintingStyle.fill;
      canvas.drawRect(Rect.fromLTRB(left, top - 36, left + 68, top), labelBg);

      // Digit symbol
      TextPainter digitPainter = TextPainter(
        text: TextSpan(
          text: result.arabicDigit,
          style: TextStyle(
            color: Colors.white,
            fontSize: 20,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      );
      digitPainter.layout();
      digitPainter.paint(canvas, Offset(left + 5, top - 34));

      // NEW: Confidence percentage next to the digit symbol
      TextPainter confPainter = TextPainter(
        text: TextSpan(
          text: result.confidencePercent,
          style: TextStyle(
            color: Colors.white.withOpacity(0.9),
            fontSize: 11,
            fontWeight: FontWeight.w500,
          ),
        ),
        textDirection: TextDirection.ltr,
      );
      confPainter.layout();
      confPainter.paint(canvas, Offset(left + 30, top - 26));
    }
  }

  @override
  bool shouldRepaint(BoundingBoxPainter oldDelegate) => true;
}