"""Find the Kuroko v2 weights: the local training output if it is there, else download from Hugging Face."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.join(HERE, "results", "run", "model_v2.safetensors")
REPO, FILE = "yAissin/kuroko", "v2/model_v2.safetensors"

def config():
    return json.load(open(os.path.join(HERE, "config_v2.json")))

def weights_path():
    if os.path.exists(LOCAL):
        return LOCAL
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE)

def load_unet(device="cuda"):
    from safetensors.torch import load_file
    from train import UNet
    c = config()
    net = UNet(c["ch"], tuple(c["mult"]), tuple(c["attn_res"]), c["num_res"], c["size"]).to(device).eval()
    net.load_state_dict(load_file(weights_path()))
    return net
