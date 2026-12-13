"""Conversion: predict the recording of one individual from the recording of another (other signal type, other species).

    python examples/03_convert.py [things-meg/sub-01] [tvsd-mua/monkey-F]
"""
import sys

import neuroplato as npl
from neuroplato.data import bin_time, load_example, pearson

source_name = sys.argv[1] if len(sys.argv) > 1 else "things-meg/sub-01"
target_name = sys.argv[2] if len(sys.argv) > 2 else "tvsd-mua/monkey-F"
model = npl.NeuroPlato.from_pretrained()
src, tgt = load_example(source_name), load_example(target_name)

# one prediction per image of the source recording (its presentations are pooled); rows follow src.query_images
predicted = model.convert(src.trials, src.source, tgt.source, labels=src.trial_image, valid=src.mask)

# score on the images that the target was also shown
column = {image_id: n for n, image_id in enumerate(tgt.image_ids)}
rows = [n for n, i in enumerate(src.query_images) if src.image_ids[i] in column]
if len(rows) < 4:
    raise SystemExit(f"Only {len(rows)} shared test images. Choose two recordings with at least four.")
measured = tgt.measured[[column[src.image_ids[src.query_images[n]]] for n in rows]]
r = pearson(bin_time(predicted[rows], tgt.bin), measured)
print(f"{src.name} -> {tgt.name}: predicted {tuple(predicted.shape)} from {len(src.trials)} presentations")
print(f"correlation with the measured response of the target across {len(rows)} shared images: mean r = {r.mean():.3f}")
