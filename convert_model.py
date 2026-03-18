import os
os.environ["PYTHONIOENCODING"] = "utf-8"

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import torch
from transformers import AutoModelForImageClassification
import onnx

MODEL_NAME = "umm-maybe/AI-image-detector"
TEMP_PATH = "assets/ai_detector_temp.onnx"
OUTPUT_PATH = "assets/ai_detector.onnx"

print("Downloading model...")
model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
model.eval()

print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

print("Converting to ONNX...")
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    TEMP_PATH,
    input_names=["input"],
    output_names=["output"],
    opset_version=14,
)

# Merge external data into a single file
print("Merging into single ONNX file...")
onnx_model = onnx.load(TEMP_PATH, load_external_data=True)
onnx.save_model(
    onnx_model,
    OUTPUT_PATH,
    save_as_external_data=False,
)

# Cleanup temp files
if os.path.exists(TEMP_PATH):
    os.remove(TEMP_PATH)
temp_data = TEMP_PATH + ".data"
if os.path.exists(temp_data):
    os.remove(temp_data)

size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
print(f"Model saved to {OUTPUT_PATH} ({size_mb:.1f} MB)")
print("Done!")
