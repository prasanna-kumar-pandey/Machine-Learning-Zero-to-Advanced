# Day 095 · Saving, Loading and Versioning Models — Exporting to ONNX for portable inference
# Run: python example_3.py

import os
import torch

model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
dummy = torch.randn(1, 4)
try:
    torch.onnx.export(model, dummy, "model.onnx", input_names=["features"], output_names=["logits"],
                      dynamic_axes={"features": {0: "batch"}})
    print("exported model.onnx:", os.path.getsize("model.onnx"), "bytes")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession("model.onnx")
        print("ONNX Runtime output:", sess.run(None, {"features": dummy.numpy()})[0].round(3))
        print("PyTorch output     :", model(dummy).detach().numpy().round(3))
    except ImportError:
        print("pip install onnxruntime  -> to run the exported model without PyTorch")
    os.remove("model.onnx")
except Exception as e:
    print("ONNX export needs: pip install onnx onnxscript  |", type(e).__name__)
