---
tags:
  - neuroscience
  - calcium-imaging
  - mouse
  - brain-decoding
license: other
license_name: mitnc-1.0
license_link: LICENSE
---

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="../assets/neuroplato-wordmark.svg" width="440">
  </picture>

  <h3>Mouse calcium decoder · Sensorium 2022</h3>

  <p>
    <a href="https://arxiv.org/abs/2612.24909"><img alt="arXiv 2612.24909" src="https://img.shields.io/badge/arXiv-2612.24909-b31b1b?style=for-the-badge"></a>
    <a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2a78d6?style=for-the-badge"></a>
    <a href="https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-mouse--sensorium2022-ffcc4d?style=for-the-badge"></a>
    <a href="https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022/blob/main/LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-c0392b?style=for-the-badge"></a>
  </p>
</div>

Which image is this mouse looking at? This model reads the activity of thousands of neurons in mouse primary visual cortex (two-photon calcium imaging) and picks the seen image out of 100 candidates. It is the NeuroPlato decoder behind the Sensorium 2022 result in Fig. 5 of [arXiv v1](https://arxiv.org/abs/2612.24909v1). arXiv v2 uses a different decoder, which reaches 86.9%.

<table>
<tr>
<td align="center" width="33%"><h2>92.2%</h2>top-1 among 100 test images<br><sub>chance 1%</sub></td>
<td align="center" width="33%"><h2>99.0%</h2>top-5 among 100 test images<br><sub>chance 5%</sub></td>
<td align="center" width="33%"><h2>65.0%</h2>from a single presentation<br><sub>chance 1%</sub></td>
</tr>
</table>

## Results

Top-1 identification among the 100 images of the official Sensorium 2022 test set. Each test image is shown 9–10 times; the responses to its presentations are averaged ("averaged") or used one at a time ("single trial").

### Against baselines (mean of the 4 mice)

**Decoders.** Each method maps the neural responses of a mouse into a space shared with images and picks the closest of the 100 test images.

| Method | Top-1, averaged | Top-1, single trial |
|:--|--:|--:|
| **NeuroPlato (this model)** | **92.2%** | **65.0%** |
| Ridge regression → NeuroPlato image features | 85.0% | 53.7% |
| Contrastive MLP decoder → NeuroPlato image features | 79.4% | 43.9% |
| Ridge regression → AlexNet conv3 | 69.8% | 49.0% |
| Ridge regression → CORnet-S V1 | 56.8% | 38.6% |
| Ridge regression → ResNet-50 layer 3 | 37.0% | 21.8% |
| POYO+ architecture, trained from scratch | 19.1% | 30.3% |
| Ridge regression → CLIP ViT-H/14 embedding | 7.3% | 5.9% |
| Chance | 1.0% | 1.0% |

<sub>All rows use the same training images and responses and the same 100-image test. Ridge rows are fitted per mouse; the contrastive MLP and POYO+ rows share one network across the 4 mice (mean of 3 seeds). Pretrained POYO+ weights are not public, so its architecture is trained here on these recordings.</sub>

**Encoding models (a different setting).** A Sensorium-style encoding model is trained for each mouse to predict its neural responses from an image. Each test response is assigned to the candidate image whose predicted response correlates best with it. This reaches **99.0%** averaged and **82.3%** single trial on the same test, ahead of every decoder above. It needs a trained encoder for each mouse and can only rank a fixed set of candidate images; it gives no embedding of the brain activity.

<sub>OmniMouse is not listed for Sensorium 2022 because its pretraining data include the Sensorium 2022 test responses. On a calcium dataset outside its pretraining data (MTSD, 100 images), a decoder on the frozen OmniMouse core reaches 32.4% top-1, against 42.6% for a NeuroPlato decoder trained on MTSD (not this checkpoint).</sub>

### Per mouse

| Mouse (recording) | NeuroPlato top-1 | top-5 | single trial | Ridge top-1 |
|:--|--:|--:|--:|--:|
| 21067-10-18 | **87%** | 99% | **57.9%** | 72% |
| 22846-10-16 | 91% | 99% | **64.6%** | **92%** |
| 23343-5-17 | **95%** | 99% | **60.9%** | 90% |
| 23656-14-22 | **96%** | 99% | **76.7%** | 86% |
| **Mean** | **92.2%** | **99.0%** | **65.0%** | 85.0% |

<sub>Ridge: ridge regression → NeuroPlato image features, the strongest decoder baseline above. Three training runs with different seeds give 92.2%, 91.5% and 93.5%; this checkpoint is the first.</sub>

**A new mouse.** The model also reads a fifth recording (mouse 23964) that it never saw in training, with no weight update: **59%** top-1 (single trial 28.6%). A ridge regression fitted on that mouse's own training data reaches 85%, so for a new animal, fitting a decoder on its own data is still the better choice.

## Quickstart

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git && cd NeuroPlato
python -m pip install ".[vision]"
python examples/05_mouse_sensorium2022.py --data /path/to/Sensorium2022
```

The script downloads these weights, reads the five official recordings (`static*-GrayImageNet-*.zip` from [Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022)) and prints the table above: 87 / 91 / 95 / 96, mean 92.25%. In Python:

```python
import torch
from neuroplato.calcium import MouseCalciumDecoder, identify

model = MouseCalciumDecoder.from_pretrained(device="cuda")  # this repository
x = model.standardize("21067-10-18", responses, groups)      # presentations x neurons -> images x neurons
z = model.embed("21067-10-18", x)                            # brain -> images x 1024
g = model.embed_image(grids)                                 # image -> images x 1024
correct = identify(z, g) == torch.arange(len(g))
```

## Files

| File | Size | Content |
|:--|--:|:--|
| `model.safetensors` | 307 MB | 76.6M values: decoder, one card per recording (neuron weights and normalization), image side |
| `config.json` | 1 KB | Architecture and the five recordings |

The frozen image encoder (OpenCLIP ViT-H/14 of [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)) is downloaded on first use.

<details>
<summary><b>Scope and limits</b></summary>

- Reads the five Sensorium 2022 recordings above, in their official neuron order. Other recordings would need their own neuron weights, which this release cannot compute.
- Identifies images within a known set of candidates; it does not reconstruct images.
- Fine-tuned from an earlier NeuroPlato base model on the training images of the four mice above. Its embeddings cannot be compared with those of [`neuroplato-base`](https://huggingface.co/NeuroPlato/neuroplato-base).
- For research on mouse vision only; not validated for any clinical or individual use.

</details>

## License and citation

Code: [MIT + NO CLAUDE (MITNC-1.0)](../LICENSE). Weights: [MIT + NO CLAUDE License (MITNC-1.0)](https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022/blob/main/LICENSE). The Sensorium 2022 data are not redistributed; obtain them from the [original source](https://gin.g-node.org/cajal/Sensorium2022) under its terms.

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Wang, Liyuan and Jia, Xiaoxuan},
  journal = {arXiv preprint arXiv:2612.24909},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.24909}
}

@article{willeke2022sensorium,
  title   = {The Sensorium competition on predicting large-scale mouse primary visual cortex activity},
  author  = {Willeke, Konstantin F. and others},
  journal = {arXiv preprint arXiv:2206.08666},
  year    = {2022}
}
```
