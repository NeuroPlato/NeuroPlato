"""Encoding: predict the response of every sensor of an individual to the test images, compare with the measurement.

    python examples/02_encode.py [tvsd-mua/monkey-F]
"""
import sys

import neuroplato as npl
from neuroplato.data import bin_time, load_example, pearson

name = sys.argv[1] if len(sys.argv) > 1 else "tvsd-mua/monkey-F"
model = npl.NeuroPlato.from_pretrained()
ex = load_example(name)
print(ex)

predicted = model.encode(ex.gallery_z, ex.source)  # images x sensors x samples, from the image embeddings alone
r = pearson(bin_time(predicted, ex.bin), ex.measured)  # correlation across images, per sensor and time bin
print(f"predicted response {tuple(predicted.shape)}")
print(f"correlation with the measured mean response across {len(ex.image_ids)} test images: mean r = {r.mean():.3f}, best sensor x time bin r = {r.max():.3f}")
if ex.source.signal_type != "fmri":
    rate = model.config["tokenizer"]["sampling_rate"][ex.source.signal_type]
    peak = int(r.mean(0).argmax())
    print(f"accuracy peaks {1000 * (peak + 0.5) * ex.bin / rate:.0f} ms after image onset (mean r = {r.mean(0)[peak]:.3f})")
