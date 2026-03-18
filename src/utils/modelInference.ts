import { InferenceSession, Tensor } from "onnxruntime-react-native";
import { Asset } from "expo-asset";
import * as FileSystem from "expo-file-system/legacy";
import { preprocessImage } from "./imageProcessing";

let session: InferenceSession | null = null;

export interface DetectionResult {
  label: "AI Generated" | "Real";
  confidence: number;
}

/**
 * Load the ONNX model. Call once at app startup.
 */
export async function loadModel(): Promise<void> {
  if (session) return;

  const asset = Asset.fromModule(require("../../assets/ai_detector.onnx"));
  await asset.downloadAsync();

  if (!asset.localUri) {
    throw new Error("Failed to download model asset");
  }

  // Bump this version when the model file changes to force a re-copy
  const MODEL_VERSION = "v4";
  const modelDir = FileSystem.documentDirectory + "models/";
  const modelPath = modelDir + `ai_detector_${MODEL_VERSION}.onnx`;

  const dirInfo = await FileSystem.getInfoAsync(modelDir);
  if (!dirInfo.exists) {
    await FileSystem.makeDirectoryAsync(modelDir, { intermediates: true });
  }

  const fileInfo = await FileSystem.getInfoAsync(modelPath);
  if (!fileInfo.exists) {
    await FileSystem.copyAsync({
      from: asset.localUri,
      to: modelPath,
    });
  }

  session = await InferenceSession.create(modelPath);
}

/**
 * Run inference with test-time augmentation:
 * 3 variants (center crop, flipped, full resize) averaged for robust results.
 */
export async function classifyImage(
  imageUri: string
): Promise<DetectionResult> {
  if (!session) {
    throw new Error("Model not loaded. Call loadModel() first.");
  }

  const tensors = await preprocessImage(imageUri);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  console.log(`[AI Detector] Model inputs: ${session.inputNames}`);
  console.log(`[AI Detector] Model outputs: ${session.outputNames}`);

  let totalAiProb = 0;
  let totalRealProb = 0;

  for (let i = 0; i < tensors.length; i++) {
    const tensorData = tensors[i];

    // Log a sample of tensor values to verify preprocessing
    console.log(
      `[AI Detector] Tensor ${i} sample values: ${tensorData[0].toFixed(4)}, ${tensorData[1].toFixed(4)}, ${tensorData[2].toFixed(4)}`
    );

    const inputTensor = new Tensor("float32", tensorData, [1, 3, 224, 224]);
    const feeds: Record<string, Tensor> = { [inputName]: inputTensor };

    const results = await session.run(feeds);
    const data = results[outputName].data as Float32Array;

    // Log raw model output logits
    console.log(
      `[AI Detector] Raw logits ${i}: [${Array.from(data).map((v) => v.toFixed(4)).join(", ")}]`
    );

    // Softmax: [0] = Deepfake, [1] = Real
    const maxVal = Math.max(data[0], data[1]);
    const exp0 = Math.exp(data[0] - maxVal);
    const exp1 = Math.exp(data[1] - maxVal);
    const sum = exp0 + exp1;

    totalAiProb += exp0 / sum;
    totalRealProb += exp1 / sum;
  }

  const count = tensors.length;
  const avgAiProb = totalAiProb / count;
  const avgRealProb = totalRealProb / count;

  console.log(
    `[AI Detector] Final: AI=${(avgAiProb * 100).toFixed(2)}%, Real=${(avgRealProb * 100).toFixed(2)}%`
  );

  if (avgAiProb > avgRealProb) {
    return {
      label: "AI Generated",
      confidence: Math.round(avgAiProb * 10000) / 100,
    };
  } else {
    return {
      label: "Real",
      confidence: Math.round(avgRealProb * 10000) / 100,
    };
  }
}
