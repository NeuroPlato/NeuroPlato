"""Your own images: embed them and predict the response they would evoke in any individual with a source card.

Needs the vision extra (pip install ".[vision]"); the frozen image encoder (about 2.5 GB) is downloaded on first use.

    python examples/04_your_own_images.py examples/images/cat.jpg examples/images/hovercraft.jpg [--source things-meg/sub-01]
"""
import argparse

import neuroplato as npl
from neuroplato.vision import ImageFeatures

p = argparse.ArgumentParser()
p.add_argument("images", nargs="+")
p.add_argument("--source", default="things-meg/sub-01")
a = p.parse_args()

model = npl.NeuroPlato.from_pretrained()
source = model.source(a.source)  # sensor description of the individual to predict
grids = ImageFeatures()(a.images)  # patch features of four layers of the frozen encoder
z = model.embed_image(grids, group=source.group)  # images x 1024, in the shared space
response = model.encode(z, source)  # images x sensors x samples
print(f"{len(a.images)} image(s) -> embedding {tuple(z.shape)} -> predicted {source.signal_type.upper()} response {tuple(response.shape)} for {source.name}")
