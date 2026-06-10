import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'home_screen.dart';

// Entry point — runs first when the app launches.
void main() async {
  // Needed before any async work in main()
  WidgetsFlutterBinding.ensureInitialized();

  // Lock orientation to portrait so the camera preview
  // and bounding-box coordinates always line up correctly
  await SystemChrome.setPreferredOrientations([
    DeviceOrientation.portraitUp,
  ]);

  runApp(ArabicDigitApp());
}

class ArabicDigitApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Arabic Digit Recognizer',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        primarySwatch: Colors.blue,
        // NEW: Material 3 gives more polished default widgets
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.blue,
          brightness: Brightness.light,
        ),
      ),
      home: HomeScreen(),
    );
  }
}