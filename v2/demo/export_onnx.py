"""Export the v2 EMA weights to ONNX for the in-browser demo, and check it against PyTorch."""
import sys, json, time, numpy as np, torch
sys.path.insert(0, "..")
from weights import load_unet                         # local weights, or downloaded from Hugging Face

net = load_unet("cpu")
print("weights:", sum(p.numel() for p in net.parameters()) / 1e6, "M")

x = torch.randn(2, 1, 128, 128)
t = torch.tensor([999.0, 400.0])
with torch.no_grad():
    ref = net(x, t).numpy()
torch.onnx.export(net, (x, t), "unet.onnx", input_names=["x", "t"], output_names=["v"],
                  dynamic_axes={"x": {0: "n"}, "t": {0: "n"}, "v": {0: "n"}},
                  opset_version=17, dynamo=False)

import onnxruntime as ort
s = ort.InferenceSession("unet.onnx", providers=["CPUExecutionProvider"])
out = s.run(None, {"x": x.numpy(), "t": t.numpy()})[0]
print("max diff vs torch:", float(np.abs(out - ref).max()), " ref scale:", float(np.abs(ref).max()))
t0 = time.time(); s.run(None, {"x": x[:1].numpy(), "t": t[:1].numpy()}); print("1 picture, 1 step on CPU: %.2f s" % (time.time() - t0))
