import * as ImageManipulator from "expo-image-manipulator";
import { Buffer } from "buffer";
import * as jpeg from "jpeg-js";

const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/**
 * Preprocess an image URI into a normalized Float32Array tensor
 * in NCHW format [1, 3, 224, 224] for ONNX model inference.
 */
export async function preprocessImage(
  imageUri: string
): Promise<Float32Array> {
  // Resize to 224x224 and get base64 JPEG
  const manipulated = await ImageManipulator.manipulateAsync(
    imageUri,
    [{ resize: { width: IMAGE_SIZE, height: IMAGE_SIZE } }],
    { format: ImageManipulator.SaveFormat.JPEG, base64: true }
  );

  if (!manipulated.base64) {
    throw new Error("Failed to get base64 image data");
  }

  // Decode JPEG to raw RGBA pixel data
  const buf = Buffer.from(manipulated.base64, "base64");
  const { data: rgbaData, width, height } = jpeg.decode(buf, {
    useTArray: true,
    formatAsRGBA: true,
  });

  // Convert RGBA to normalized NCHW Float32Array [1, 3, 224, 224]
  const totalPixels = width * height;
  const tensor = new Float32Array(1 * 3 * totalPixels);

  for (let i = 0; i < totalPixels; i++) {
    const rgbaIdx = i * 4;
    const r = rgbaData[rgbaIdx] / 255.0;
    const g = rgbaData[rgbaIdx + 1] / 255.0;
    const b = rgbaData[rgbaIdx + 2] / 255.0;

    // NCHW layout: channel 0 (R), then channel 1 (G), then channel 2 (B)
    tensor[i] = (r - MEAN[0]) / STD[0];
    tensor[totalPixels + i] = (g - MEAN[1]) / STD[1];
    tensor[2 * totalPixels + i] = (b - MEAN[2]) / STD[2];
  }

  return tensor;
}
