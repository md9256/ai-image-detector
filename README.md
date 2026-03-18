# AI Image Detector

A cross-platform mobile application that detects whether an image is AI-generated or real using on-device machine learning inference.

## Features

- Classify images as **AI-generated** or **Real** with a confidence percentage
- Take photos with the camera or select from the photo library
- On-device inference using ONNX Runtime (no server required, works offline)
- Test-time augmentation (center crop, horizontal flip, full resize) for improved accuracy

## Tech Stack

- **React Native** with **Expo SDK 54**
- **TypeScript**
- **ONNX Runtime React Native** for on-device model inference
- **Swin Transformer** (umm-maybe/AI-image-detector) pre-trained model
- **EAS Build** for iOS and Android builds

## Project Structure

```
ai_app/
├── assets/
│   └── ai_detector.onnx          # Swin Transformer ONNX model (~339MB)
├── src/
│   ├── utils/
│   │   ├── imageProcessing.ts     # Image preprocessing & test-time augmentation
│   │   └── modelInference.ts      # ONNX model loading & inference
│   └── types/
│       └── assets.d.ts            # TypeScript declarations
├── App.tsx                        # Main UI
├── app.json                       # Expo config
├── eas.json                       # EAS Build profiles
├── metro.config.js                # Metro bundler config (.onnx support)
├── convert_model.py               # PyTorch to ONNX conversion script
└── tsconfig.json
```

## How It Works

1. User selects or captures an image
2. The image is preprocessed into 3 variants (center crop, flipped, full resize) using ImageNet normalization
3. Each variant is converted to a normalized NCHW tensor `[1, 3, 224, 224]`
4. ONNX Runtime runs inference on each tensor
5. Results are averaged via softmax to produce a final classification with confidence

## Prerequisites

- Node.js
- Expo CLI
- EAS CLI (`npm install -g eas-cli`)
- Apple Developer account (for iOS builds)

## Getting Started

```bash
# Install dependencies
npm install

# Start development server
npx expo start --dev-client

# Build for iOS
npx eas build --platform ios --profile preview

# Build for Android
npx eas build --platform android --profile preview

# Production build
npx eas build --platform ios --profile production
```

## Model Conversion

To convert the PyTorch model to ONNX:

```bash
pip install torch transformers onnx onnxscript
python convert_model.py
```
