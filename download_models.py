"""Download all MiniMax H3 models needed by the Geekatplay Storyboard pack.

Run it with any Python (double-click install_models.bat on Windows):

    python download_models.py            # required models
    python download_models.py --turbo    # also the optional Turbo 4-step LoRA

Files land in ComfyUI/models/{diffusion_models,text_encoders,vae,loras}.
Existing files are skipped; interrupted downloads resume.
"""

import argparse
import os
import sys
import urllib.request

HF = "https://huggingface.co"

REQUIRED = [
    ("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
     HF + "/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    ("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
     HF + "/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    ("vae", "minimax_h3_video_vae_fp16.safetensors",
     HF + "/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"),
    ("vae", "minimax_h3_audio_vae_fp32.safetensors",
     HF + "/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"),
]

TURBO = [
    ("loras", "minimax_h3_turbo_4step_ckpt500_pruned_comfyui.safetensors",
     HF + "/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/main/minimax_h3_turbo_4step_ckpt500_pruned_comfyui.safetensors"),
]


def models_root():
    # custom_nodes/<this pack>/download_models.py -> ComfyUI/models
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
    if not os.path.isdir(root):
        sys.exit("Could not find ComfyUI models folder at %s" % root)
    return root


def download(url, dest):
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "geekatplay-storyboard"})
    if have:
        req.add_header("Range", "bytes=%d-" % have)
    with urllib.request.urlopen(req) as resp:
        total = have + int(resp.headers.get("Content-Length", 0))
        mode = "ab" if have and resp.status == 206 else "wb"
        done = have if mode == "ab" else 0
        with open(part, mode) as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    sys.stdout.write("\r    %6.2f%%  (%.1f / %.1f GB)"
                                     % (pct, done / 1e9, total / 1e9))
                    sys.stdout.flush()
    print()
    os.replace(part, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turbo", action="store_true", help="also download the Turbo 4-step LoRA")
    args = ap.parse_args()

    root = models_root()
    items = REQUIRED + (TURBO if args.turbo else [])
    for folder, name, url in items:
        dest_dir = os.path.join(root, folder)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, name)
        if os.path.exists(dest):
            print("[skip] %s already present" % name)
            continue
        print("[down] %s -> models/%s" % (name, folder))
        download(url, dest)
    print("\nAll done. Restart ComfyUI (or refresh the model lists) and load the storyboard workflow.")


if __name__ == "__main__":
    main()
