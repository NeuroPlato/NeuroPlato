---
tags:
  - neuroscience
  - calcium-imaging
  - mouse
  - brain-decoding
license: apache-2.0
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
    <a href="https://www.apache.org/licenses/LICENSE-2.0"><img alt="License Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-3da639?style=for-the-badge"></a>
  </p>
</div>

This is the decoder behind the Sensorium 2022 result of the NeuroPlato paper (arXiv v1, Fig. 5). It reads mouse V1 calcium imaging and identifies which of 100 test images the mouse saw: **92.2% top-1** (mean of the four training mice, chance 1%).

| | |
|:--|:--|
| **Input** | Deconvolved two-photon responses of mouse V1 neurons, 50–550 ms after image onset |
| **Output** | A 1,024-d embedding, compared with image embeddings by cosine similarity |
| **Recordings** | The five Sensorium 2022 recordings with released test responses (four training mice, one held out) |
| **Size** | 76.6M stored values, float32, 307 MB |
| **Weights** | [NeuroPlato/neuroplato-mouse-sensorium2022](https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022) on Hugging Face |
| **Code** | [`neuroplato.calcium`](../src/neuroplato/calcium.py) · [example script](../examples/05_mouse_sensorium2022.py) |

This is a separate model from [`neuroplato-base`](MODEL_CARD.md), and its embeddings cannot be compared with those of the base model.

## 📊 Results

Top-1 identification among the 100 test images of each recording. This is the official test tier, with responses averaged over the 9–10 repetitions of each image. Chance is 1%.

| Recording | Mouse | Paper | This release |
|:--|:--|--:|--:|
| 21067-10-18 | training | 87% | 87% |
| 22846-10-16 | training | 91% | 91% |
| 23343-5-17 | training | 95% | 95% |
| 23656-14-22 | training | 96% | 96% |
| **Mean of four** | | **92.25%** | **92.25%** |
| 23964-4-22 | held out | 59% | 60% |

The release numbers come from running the example script on the official zip files, at the paper's precision: the vision encoder in float16, and the decoder and image tower under bfloat16 autocast. In full float32 a few close calls flip: mouse 22846 drops to 90%, so the mean is 92.0%. On identical inputs, the release code and the research code agree to a cosine similarity of 0.9999999.

The held-out mouse never took part in training. Its neuron weights come only from the description of each neuron, with no per-neuron correction. These descriptions use the tuning fingerprints, which are computed from that mouse's own training image–response pairs. This is a few-shot setting with no weight update.

## 🚀 Quickstart

Download the [Sensorium 2022 data](https://gin.g-node.org/cajal/Sensorium2022) first. Then run:

```bash
python -m pip install ".[vision]"   # from the root of this repository
python examples/05_mouse_sensorium2022.py --data /path/to/Sensorium2022 --device cuda
```

The script reads the official zip files of the five recordings. It checks that their neuron order and standardisation statistics match the decoder, then scores the 100 test images of each recording.

The same steps in Python:

```python
import torch
from neuroplato.calcium import MouseCalciumDecoder, identify

model = MouseCalciumDecoder.from_pretrained(device="cuda")

x = model.standardize("21067-10-18", responses, groups)  # responses: presentations × neurons; groups: the presentations of each image
z = model.embed("21067-10-18", x)                         # images × 1024
g = model.embed_image(grids)                              # neuroplato.vision.ImageFeatures of the same images

correct = identify(z, g) == torch.arange(len(g))
```

The frozen vision encoder is downloaded on first use. It is OpenCLIP ViT-H/14, the image encoder of [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder), and is not included in the weights repository.

## 🏗️ Model

**How a response is read**

1. Responses are standardised per neuron with the statistics of the training presentations, averaged over the repetitions of each image, and clipped at ±8.
2. The neurons are grouped into 128 spatial patches. A patch token is the sum, over the neurons in the patch, of response × neuron weight.
3. Four Transformer blocks process the patch tokens. Forty queries read them out, and a rank-512 linear path is added.
4. A latency-conditioned head outputs the embedding.

**Neuron weights ("mouse cards")**

- The model computes each neuron's weights from a description of that neuron: its cortical position and a tuning fingerprint.
- In the four training mice, a learned per-neuron correction is added.
- The weights are stored per recording, in the neuron order of the official release.
- As a result, the decoder can read only the five recordings listed below.

**Training**

- The decoder starts from an earlier version of the base model.
- All weights were fine-tuned on the Sensorium 2022 training images of the four training mice, in one run with seed 0.
- The checkpoint at step 17,500 was chosen on the official validation images.

**Embedding space**

- The target is the 4 × 4 feature map of an earlier image tower.
- It is projected onto its first 1,024 principal axes, which hold 97.1% of the variance.
- The image tower and the projection ship with the decoder.

## 📁 Files

| File | Content |
|:--|:--|
| `config.json` | Architecture and the list of recordings |
| `model.safetensors` | 76.6M values: shared decoder 15.4M · five mouse cards 30.5M · image tower 13.9M · principal axes 16.8M |

## 🐭 Recordings

These come from [Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022) (Willeke et al., 2022).

| Recording | Mouse | Neurons |
|:--|:--|--:|
| 21067-10-18 | training | 8,372 |
| 22846-10-16 | training | 7,344 |
| 23343-5-17 | training | 7,334 |
| 23656-14-22 | training | 8,107 |
| 23964-4-22 | held out | 8,098 |

- **Decoder training** used the training tier of the four training mice.
- **Checkpoint selection** used the validation tier of the same mice.
- **The test tier** was used only for the scores above.

The data are not redistributed. Please obtain them from the original source under its terms.

## ⚠️ Intended use and limitations

This decoder is for research on visual responses in mouse V1. It is not validated for clinical use or for decisions about individuals.

- **Recordings.** It reads only the five recordings above, in their official neuron order. A new recording would need its own mouse card, and this release cannot compute one.
- **Task.** It identifies images within a known gallery of 100 grey natural images, with responses averaged over repetitions. Single presentations score lower.
- **Scope.** This release does not include the reconstructions or the paper's other mouse results: MTSD Neuropixels, Allen, Du et al. 2025 and Sensorium 2023 video.

## 📜 License

The weights and the inference code are released under [Apache 2.0](../LICENSE).

## 📖 Citation

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Wang, Liyuan and Jia, Xiaoxuan},
  journal = {arXiv preprint arXiv:2612.24909},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.24909}
}
```

Please also cite the Sensorium 2022 dataset: Willeke, K. F. et al. *The Sensorium competition on predicting large-scale mouse primary visual cortex activity*. arXiv:2206.08666 (2022).
