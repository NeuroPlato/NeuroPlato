"""Images -> the patch features the image tower reads.

The frozen vision encoder is OpenCLIP ViT-H/14 (LAION-2B), in the copy distributed as the image encoder of IP-Adapter
(``h94/IP-Adapter``, sub-folder ``models/image_encoder``; about 2.5 GB, downloaded on first use). It is not part of the
NeuroPlato weights. Needs ``pip install ".[vision]"``.

    features = ImageFeatures()                       # loads the encoder
    grids = features(["cat.jpg", "dog.jpg"])         # {8: B x 8 x 8 x 1280, 11: B x 16 x 16 x 1280, 16: ..., 24: ...}
    z = model.embed_image(grids, group=source.group)
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

ENCODER_REPO, ENCODER_SUBFOLDER = "h94/IP-Adapter", "models/image_encoder"
LAYERS = (8, 11, 16, 24)
FULL_RESOLUTION = (11,)  # 16 x 16 patch grid; the other layers are averaged 2 x 2 to 8 x 8


class ImageFeatures:
    def __init__(self, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32, encoder: str | None = None):
        """encoder: a local copy of the encoder folder (the ``models/image_encoder`` folder of ``h94/IP-Adapter``);
        default: downloaded from the Hub."""
        try:
            from transformers import CLIPVisionModelWithProjection

            try:  # the PIL-based processor, as used for the features the model was trained on
                from transformers import CLIPImageProcessorPil as CLIPImageProcessor
            except ImportError:  # older transformers: CLIPImageProcessor is the PIL-based one
                from transformers import CLIPImageProcessor
        except ImportError as e:  # pragma: no cover
            raise ImportError('image features need the vision extra: pip install ".[vision]"') from e
        self.device, self.dtype = torch.device(device), dtype
        src = dict(pretrained_model_name_or_path=encoder) if encoder else dict(pretrained_model_name_or_path=ENCODER_REPO, subfolder=ENCODER_SUBFOLDER)
        self.encoder = CLIPVisionModelWithProjection.from_pretrained(**src, torch_dtype=dtype).to(self.device).eval()
        self.processor = CLIPImageProcessor()  # 224 px, CLIP normalisation

    @torch.no_grad()
    def __call__(self, images, batch_size: int = 16, return_global: bool = False):
        """images: list of file paths or PIL images -> dict layer -> B x H x W x 1280 (float32, on CPU).

        return_global=True also returns the encoder's global image embedding (B x 1024), the target of ``ImageTower.anchor``.
        """
        from PIL import Image

        out = {l: [] for l in LAYERS}
        glob = []
        for i in range(0, len(images), batch_size):
            ims = [im.convert("RGB") if isinstance(im, Image.Image) else Image.open(im).convert("RGB") for im in images[i : i + batch_size]]
            px = self.processor(images=ims, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            o = self.encoder(px, output_hidden_states=True)
            for l in LAYERS:
                h = o.hidden_states[l][:, 1:].reshape(len(ims), 16, 16, -1).float()
                if l not in FULL_RESOLUTION:
                    h = F.avg_pool2d(h.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                out[l].append(h.cpu())
            glob.append(o.image_embeds.float().cpu())
        grids = {l: torch.cat(v) for l, v in out.items()}
        return (grids, torch.cat(glob)) if return_global else grids
