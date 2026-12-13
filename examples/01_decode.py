"""Decoding: which of the candidate images was the participant looking at?

    python examples/01_decode.py [things-eeg2/sub-01]
"""
import sys

import neuroplato as npl
from neuroplato.data import load_example

name = sys.argv[1] if len(sys.argv) > 1 else "things-eeg2/sub-01"
model = npl.NeuroPlato.from_pretrained()
ex = load_example(name)
print(ex)

z = model.embed_brain(ex.trials, ex.source, valid=ex.mask)  # presentations x 1024
for repetitions in (1, 4, None):
    keep = ex.trial_rep < repetitions if repetitions else slice(None)
    query, images = npl.pool(z[keep], ex.trial_image[keep])  # one embedding per image
    rank = npl.rank_of(query, ex.gallery_z, images)  # 0 = the seen image is the nearest candidate
    n = "all" if repetitions is None else repetitions
    print(f"{n:>3} presentation(s) per image: top-1 {100 * (rank == 0).float().mean():5.1f} %, top-5 {100 * (rank < 5).float().mean():5.1f} %  ({len(ex.image_ids)} candidates)")

top, similarity = npl.retrieve(query[:3], ex.gallery_z, k=3)
for i, t in zip(images[:3], top):
    print(f"shown: {ex.concepts[i]:<18} decoded: {', '.join(ex.concepts[j] for j in t)}")
