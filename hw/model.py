"""Load the published DiffusionPen model and draw one word at a time."""
import sys
from argparse import Namespace
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from PIL import Image
from torch import nn
from transformers import CanineModel, CanineTokenizer

UPSTREAM = Path(__file__).resolve().parents[1] / "vendor" / "DiffusionPen"
SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
UNET_FILE = "diffusionpen_iam_model_path/models/ema_ckpt.pt"
STYLE_FILE = "style_models/iam_style_diffusionpen.pth"
STEPS = 50


class HandwritingModel:
    def __init__(self, weights_dir: str = "weights", device: str = "cuda"):
        if not (UPSTREAM / "unet.py").exists():
            raise FileNotFoundError("Upstream code is missing. Run: python setup_weights.py")
        sys.path.append(str(UPSTREAM))
        from feature_extractor import ImageEncoder
        from unet import UNetModel

        self.device = device
        ids = [0] if device.startswith("cuda") else None
        self.tokenizer = CanineTokenizer.from_pretrained("google/canine-c")
        text_encoder = nn.DataParallel(CanineModel.from_pretrained("google/canine-c"), device_ids=ids)
        unet = UNetModel(
            image_size=(64, 256), in_channels=4, model_channels=320, out_channels=4, num_res_blocks=1,
            attention_resolutions=(1, 1), channel_mult=(1, 1), num_heads=4, num_classes=339,
            context_dim=320, vocab_size=80, text_encoder=text_encoder,
            args=Namespace(interpolation=False, mix_rate=None),
        )
        # Wrapped in DataParallel because the checkpoint keys start with "module.".
        self.unet = nn.DataParallel(unet, device_ids=ids)
        weights = Path(weights_dir)
        self.unet.load_state_dict(torch.load(weights / UNET_FILE, map_location="cpu"))
        self.unet.to(device).eval()

        # Same partial loading as upstream train.py.
        style = ImageEncoder(model_name="mobilenetv2_100", num_classes=0, pretrained=True, trainable=False)
        saved = torch.load(weights / STYLE_FILE, map_location="cpu")
        own = style.state_dict()
        match = {k: v for k, v in saved.items() if k in own and own[k].shape == v.shape}
        print(f"Style encoder: loaded {len(match)} of {len(own)} tensors")
        if not match:
            print("WARNING: no style weights matched, using ImageNet weights")
        own.update(match)
        style.load_state_dict(own)
        self.style_encoder = style.to(device).eval()

        self.vae = AutoencoderKL.from_pretrained(SD, subfolder="vae").to(device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(SD, subfolder="scheduler")

    @torch.no_grad()
    def draw(self, word: str, style: torch.Tensor, seed: int = 0) -> Image.Image:
        features = self.style_encoder(style.to(self.device))
        text = self.tokenizer([word], padding="max_length", truncation=True, return_tensors="pt",
                              max_length=40).to(self.device)
        noise = torch.Generator().manual_seed(seed)
        x = torch.randn((1, 4, 8, 32), generator=noise).to(self.device)
        self.scheduler.set_timesteps(STEPS)
        for t in self.scheduler.timesteps:
            step = torch.full((1,), t.item(), dtype=torch.long, device=self.device)
            predicted = self.unet(x, step, text, None, style_extractor=features)
            x = self.scheduler.step(predicted, t, x).prev_sample
        image = (self.vae.decode(x / 0.18215).sample / 2 + 0.5).clamp(0, 1)[0]
        array = (image.permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        return Image.fromarray(array).convert("L")
