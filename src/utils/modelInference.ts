import { InferenceSession, Tensor } from "onnxruntime-react-native";
import { Asset } from "expo-asset";
import { preprocessImage } from "./imageProcessing";

let session: InferenceSession | null = null;

export interface DetectionResult {
  label: "AI Generated" | "Real";
  confidence: number; // 0-100 percentage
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

  session = await InferenceSession.create(asset.localUri);
}

/**
 * Run inference on an image URI and return the detection result.
 */
export async function classifyImage(
  imageUri: string
): Promise<DetectionResult> {
  if (!session) {
    throw new Error("Model not loaded. Call loadModel() first.");
  }

  const tensorData = await preprocessImage(imageUri);

  const inputTensor = new Tensor("float32", tensorData, [1, 3, 224, 224]);

  // Get the model's input name
  const inputName = session.inputNames[0];
  const feeds: Record<string, Tensor> = { [inputName]: inputTensor };

  const results = await session.run(feeds);
  const outputName = session.outputNames[0];
  const output = results[outputName];

  return interpretOutput(output);
}

/**
 * Interpret the model output tensor into a human-readable result.
 * Handles both single-output (sigmoid) and two-output (softmax) models.
 */
function interpretOutput(output: Tensor): DetectionResult {
  const data = output.data as Float32Array;

  if (data.length === 1) {
    // Single output: sigmoid-style (0 = real, 1 = AI generated)
    const score = data[0];
    if (score > 0.5) {
      return {
        label: "AI Generated",
        confidence: Math.round(score * 10000) / 100,
      };
    } else {
      return {
        label: "Real",
        confidence: Math.round((1 - score) * 10000) / 100,
      };
    }
  }

  // Two outputs: [real_score, ai_score] — apply softmax
  const maxVal = Math.max(data[0], data[1]);
  const exp0 = Math.exp(data[0] - maxVal);
  const exp1 = Math.exp(data[1] - maxVal);
  const sum = exp0 + exp1;
  const realProb = exp0 / sum;
  const aiProb = exp1 / sum;

  if (aiProb > realProb) {
    return {
      label: "AI Generated",
      confidence: Math.round(aiProb * 10000) / 100,
    };
  } else {
    return {
      label: "Real",
      confidence: Math.round(realProb * 10000) / 100,
    };
  }
}
