"""Scene images from a free few-step model that runs on CPU."""
import os

import cv2
import numpy as np

from . import config

STYLE = {
    "facts": ", breathtaking nature documentary photograph, dramatic lighting, ultra detailed, vivid colors, 8k",
    "pov": ", cinematic film still, first person view, moody atmospheric lighting, epic scale, highly detailed",
    "whatif": ", epic cinematic matte painting, dramatic sky, photorealistic, highly detailed, wide angle",
    "loop": ", abstract macro photograph, iridescent, vivid saturated colors, smooth flowing shapes, no text",
}

LOOP_TEXTURES = [
    "swirling liquid metal with rainbow oil reflections", "macro of colorful soap bubble film",
    "glowing neon fluid ink in water", "crystal geode with purple and teal light",
    "molten glass in sunset colors", "aurora borealis reflected in liquid chrome",
]


class ImageGen:
    def __init__(self):
        self.pipe = None
        if config.STUB:
            return
        import torch
        from diffusers import DiffusionPipeline

        torch.set_num_threads(os.cpu_count() or 4)
        self.torch = torch
        self.pipe = DiffusionPipeline.from_pretrained(config.IMAGE_MODEL, torch_dtype=torch.float32)
        self.pipe.set_progress_bar_config(disable=True)

    def generate(self, prompt, fmt, seed):
        """Returns a BGR uint8 image of IMAGE_W x IMAGE_H."""
        if self.pipe is None:
            return _stub_image(seed)
        full = prompt.rstrip(". ") + STYLE.get(fmt, "")
        for attempt in range(3):
            g = self.torch.Generator().manual_seed(seed + attempt * 1000)
            out = self.pipe(prompt=full, num_inference_steps=config.IMAGE_STEPS, guidance_scale=8.0,
                            width=config.IMAGE_W, height=config.IMAGE_H, generator=g)
            flagged = getattr(out, "nsfw_content_detected", None)
            if flagged and flagged[0]:
                print("  image flagged by safety checker, retrying")
                continue
            rgb = np.array(out.images[0].convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _stub_image(seed)

    def close(self):
        self.pipe = None
        import gc
        gc.collect()


def _stub_image(seed):
    rng = np.random.default_rng(seed)
    h, w = config.IMAGE_H, config.IMAGE_W
    y = np.linspace(0, 1, h)[:, None, None]
    c1, c2 = rng.integers(20, 235, 3), rng.integers(20, 235, 3)
    img = (c1 * (1 - y) + c2 * y).repeat(w, axis=1).astype(np.uint8)
    for _ in range(12):
        cv2.circle(img, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(20, 140)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1, cv2.LINE_AA)
    cv2.line(img, (0, 0), (w, h), (255, 255, 255), 3, cv2.LINE_AA)  # makes motion easy to see in tests
    return cv2.GaussianBlur(img, (0, 0), 3)
