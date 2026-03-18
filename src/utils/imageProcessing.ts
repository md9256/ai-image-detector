import * as ImageManipulator from "expo-image-manipulator";
import { Buffer } from "buffer";
import * as jpeg from "jpeg-js";

const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/**
 * Decode a base64 JPEG into raw RGBA Uint8Array.
 */
function decodeJpeg(base64: string): {
  data: Uint8Array;
  width: number;
  height: number;
} {
  const buf = Buffer.from(base64, "base64");
  const raw = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
  return { data: raw.data as Uint8Array, width: raw.width, height: raw.height };
}

/**
 * Convert RGBA pixel data to a normalized NCHW Float32Array [1, 3, 224, 224].
 */
function rgbaToTensor(rgbaData: Uint8Array): Float32Array {
  const totalPixels = IMAGE_SIZE * IMAGE_SIZE;
  const tensor = new Float32Array(3 * totalPixels);

  for (let i = 0; i < totalPixels; i++) {
    const rgbaIdx = i * 4;
    const r = rgbaData[rgbaIdx] / 255.0;
    const g = rgbaData[rgbaIdx + 1] / 255.0;
    const b = rgbaData[rgbaIdx + 2] / 255.0;

    tensor[i] = (r - MEAN[0]) / STD[0];
    tensor[totalPixels + i] = (g - MEAN[1]) / STD[1];
    tensor[2 * totalPixels + i] = (b - MEAN[2]) / STD[2];
  }

  return tensor;
}

/**
 * Horizontally flip RGBA pixel data in place for a 224x224 image.
 */
function flipRgbaHorizontal(data: Uint8Array): Uint8Array {
  const flipped = new Uint8Array(data.length);
  for (let y = 0; y < IMAGE_SIZE; y++) {
    for (let x = 0; x < IMAGE_SIZE; x++) {
      const srcIdx = (y * IMAGE_SIZE + x) * 4;
      const dstIdx = (y * IMAGE_SIZE + (IMAGE_SIZE - 1 - x)) * 4;
      flipped[dstIdx] = data[srcIdx];
      flipped[dstIdx + 1] = data[srcIdx + 1];
      flipped[dstIdx + 2] = data[srcIdx + 2];
      flipped[dstIdx + 3] = data[srcIdx + 3];
    }
  }
  return flipped;
}

/**
 * Preprocess an image into multiple tensors for test-time augmentation:
 * 1. Resize shortest side to 224, center crop (proper CLIP-style preprocessing)
 * 2. Horizontally flipped version of the above
 * 3. Full image resized to 224x224 (global composition)
 *
 * Uses JPEG quality 100 for decoding (jpeg-js is reliable in React Native).
 */
export async function preprocessImage(
  imageUri: string
): Promise<Float32Array[]> {
  // Get original dimensions
  const info = await ImageManipulator.manipulateAsync(imageUri, []);
  const origW = info.width;
  const origH = info.height;

  const tensors: Float32Array[] = [];

  // --- 1. Resize shortest side to 224, then center crop ---
  const scale = IMAGE_SIZE / Math.min(origW, origH);
  const scaledW = Math.round(origW * scale);
  const scaledH = Math.round(origH * scale);
  const cropX = Math.floor((scaledW - IMAGE_SIZE) / 2);
  const cropY = Math.floor((scaledH - IMAGE_SIZE) / 2);

  const centerCropped = await ImageManipulator.manipulateAsync(
    imageUri,
    [
      { resize: { width: scaledW, height: scaledH } },
      {
        crop: {
          originX: cropX,
          originY: cropY,
          width: IMAGE_SIZE,
          height: IMAGE_SIZE,
        },
      },
    ],
    { format: ImageManipulator.SaveFormat.JPEG, base64: true }
  );

  if (!centerCropped.base64) {
    throw new Error("Failed to preprocess center crop");
  }

  const centerPixels = decodeJpeg(centerCropped.base64);
  tensors.push(rgbaToTensor(centerPixels.data));

  // --- 2. Horizontally flipped version ---
  tensors.push(rgbaToTensor(flipRgbaHorizontal(centerPixels.data)));

  // --- 3. Full image resized to 224x224 ---
  const fullResized = await ImageManipulator.manipulateAsync(
    imageUri,
    [{ resize: { width: IMAGE_SIZE, height: IMAGE_SIZE } }],
    { format: ImageManipulator.SaveFormat.JPEG, base64: true }
  );

  if (!fullResized.base64) {
    throw new Error("Failed to preprocess full resize");
  }

  const fullPixels = decodeJpeg(fullResized.base64);
  tensors.push(rgbaToTensor(fullPixels.data));

  return tensors;
}
