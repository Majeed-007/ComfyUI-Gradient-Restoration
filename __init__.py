"""Digital Solutions - Gradient Restoration for ComfyUI."""
import torch
from comfy.utils import ProgressBar
from .restore import restore


class CPUFrames:
    def __init__(self, tensor):
        self.tensor = tensor

    def __len__(self):
        return self.tensor.shape[0]

    def __getitem__(self, index):
        return self.tensor[index].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()


class GradientRestoration:
    CATEGORY = "Digital Solutions/Video"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    DESCRIPTION = "Smooth gradient patches after video decode. White mask areas allow correction. Black protects the original."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.98, "min": 0.0, "max": 1.0, "step": 0.01}),
                "radius": ("INT", {"default": 52, "min": 8, "max": 128, "step": 4}),
                "edge_protection": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "temporal": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "dither": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 2.0, "step": 0.05}),
                "show_mask": ("BOOLEAN", {"default": False}),
            },
            "optional": {"mask": ("MASK",)}
        }

    def process(self, images, strength, radius, edge_protection, temporal, dither,
                show_mask=False, mask=None):
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Expected RGB IMAGE frames [batch, height, width, 3].")
        if strength == 0 and not show_mask:
            return (images,)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim != 3 or len(mask) not in (1, len(images)):
                raise ValueError("Provide a single mask or one mask for every frame.")
            mask = CPUFrames(mask)
        output = torch.empty(images.shape, dtype=torch.float32, device="cpu")
        bar = ProgressBar(len(images))
        for i, (rgb, alpha) in enumerate(restore(
            CPUFrames(images), strength, radius, edge_protection, temporal, dither,
            mask, bar.update_absolute
        )):
            if show_mask:
                output[i].copy_(torch.from_numpy(alpha).unsqueeze(-1))
            else:
                output[i].copy_(torch.from_numpy(rgb))
        return (output,)


NODE_CLASS_MAPPINGS = {"DSGradientRestoration": GradientRestoration}
NODE_DISPLAY_NAME_MAPPINGS = {"DSGradientRestoration": "Gradient Restoration - Digital Solutions"}

