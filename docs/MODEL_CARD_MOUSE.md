---
tags:
  - neuroscience
  - calcium-imaging
  - mouse
  - brain-decoding
license: apache-2.0
---

# NeuroPlato · Mouse calcium decoder (Sensorium 2022)

This card documents the decoder behind the Sensorium 2022 result of [arXiv:2612.24909](https://arxiv.org/abs/2612.24909) (version 1, Fig. 5): **92.2 %** top-1 identification of the 100 test images, mean of the four training mice. The weights are on [Hugging Face](https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022). The code is `neuroplato.calcium` in the [inference package](https://github.com/NeuroPlato/NeuroPlato).

## Model description

The decoder maps the responses of a recorded population of mouse V1 neurons (two-photon calcium imaging, deconvolved activity 50–550 ms after image onset) to a 1,024-dimensional embedding. A matching image tower maps the same images to that space, so an image is identified by cosine similarity.

It is a separate model from [`neuroplato-base`](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/MODEL_CARD.md):

- **Training.** It started from an earlier version of the base model. All weights were then fine-tuned on the Sensorium 2022 training images of four mice (one run, seed 0). The checkpoint was chosen on the official validation images, at step 17,500.
- **Embedding space.** The target is the 4 × 4 feature map of an earlier image tower, projected on its first 1,024 principal axes (97.1 % of the variance). These embeddings cannot be compared with those of `neuroplato-base`. The image tower and the projection ship with the decoder.

How a response is read:

1. Responses are standardised per neuron with the statistics of the training presentations, averaged over the repetitions of an image, and clipped at ±8.
2. The neurons are grouped into 128 spatial patches. A patch token is the sum of response × neuron weight over its neurons.
3. Four Transformer blocks run over the patch tokens. Forty queries read them out, and a linear path of rank 512 is added.
4. A latency-conditioned head gives the embedding.

The weights of every neuron were computed by the model from a description of the neuron: its cortical position and a tuning fingerprint. In the four training mice, a learned per-neuron correction was added. These weights are stored per recording ("mouse card"), in the neuron order of the official release. The decoder therefore reads the five recordings listed below, and no others.

## Files

| Relative path | Role |
|:--|:--|
| `config.json` | Architecture and the list of recordings |
| `model.safetensors` | 76.6M stored values, float32, 307 MB: 15.4M in the shared decoder, 30.5M in the five mouse cards, 13.9M in the image tower and 16.8M in its principal axes |

The frozen vision encoder (OpenCLIP ViT-H/14, the image encoder of [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)) is not included and is downloaded on first use.

## Usage

```bash
python -m pip install ".[vision]"
python examples/05_mouse_sensorium2022.py --data /path/to/Sensorium2022 --device cuda
```

The script reads the official zip files of the five recordings. It checks that the neuron order and the standardisation statistics match the decoder, then scores the 100 test images of every recording. In Python:

```python
import torch
from neuroplato.calcium import MouseCalciumDecoder, identify

model = MouseCalciumDecoder.from_pretrained(device="cuda")
x = model.standardize("21067-10-18", responses, groups)   # presentations x neurons; groups: presentations of each image
z = model.embed("21067-10-18", x)                          # images x 1024
g = model.embed_image(grids)                               # neuroplato.vision.ImageFeatures of the same images
correct = identify(z, g) == torch.arange(len(g))
```

## Evaluation

Top-1 identification among the 100 test images of each recording (official test tier, 9–10 repetitions per image, chance 1 %):

| Recording | Role | Paper (research code) | This release, paper precision | This release, float32 |
|:--|:--|--:|--:|--:|
| 21067-10-18 | training mouse | 87 % | 87 % | 87 % |
| 22846-10-16 | training mouse | 91 % | 91 % | 90 % |
| 23343-5-17 | training mouse | 95 % | 95 % | 95 % |
| 23656-14-22 | training mouse | 96 % | 96 % | 96 % |
| **Mean of the four** | | **92.25 %** | **92.25 %** | **92.0 %** |
| 23964-4-22 | held out | 59 % | 60 % | 60 % |

Release columns: the example script run on the official zip files. "Paper precision" is how the paper evaluated: vision encoder in float16, and decoder and image tower under bfloat16 autocast. In float32, a few close calls change. On identical inputs, the release code and the research code agree to a cosine similarity of 0.9999999.

The held-out mouse was never used to train the decoder. Its neuron weights come from the descriptions alone, with no per-neuron correction. However, the tuning fingerprints are computed from that mouse's own training image–response pairs. This is a few-shot setting without weight update, not a zero-shot one.

## Intended use and limits

This decoder is for research on visual responses in mouse V1. It is not validated for any clinical or individual decision-making use.

- **Recordings.** It reads only the five Sensorium 2022 recordings it ships with, in their official neuron order. A new recording would need its own card, which this release cannot compute.
- **Task.** Identification within a known gallery of 100 grey natural images, with responses averaged over repetitions. Single presentations score lower.
- **Scope.** The other mouse results of the paper (MTSD Neuropixels, Allen, Du et al. 2025, Sensorium 2023 video) and the reconstructions are not part of this release.

## Training data

[Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022) (Willeke et al., 2022): the five recordings with released test responses (mice 21067, 22846, 23343, 23656 and 23964). Decoder training used the training tier of the first four, and checkpoint selection used their validation tier. The test tier was used only for the scores above. The data are not redistributed. Obtain them from the original source under its terms.

## License and credit

The weights are released under [Apache 2.0](https://github.com/NeuroPlato/NeuroPlato/blob/main/LICENSE), as is the inference code. Please cite the paper: Li, D., Ye, F., Wang, L. & Jia, X. *A foundation model of visual brain activity across modalities and species*. arXiv:2612.24909 (2026). Please also cite Willeke, K. F. et al. *The Sensorium competition on predicting large-scale mouse primary visual cortex activity*. arXiv:2206.08666 (2022).
