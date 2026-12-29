<div align="center">
  <img src="https://neuroplato.github.io/assets/logo/neuroplato-logo.svg" alt="NeuroPlato" width="360">

  <h3>Fine-tuned mouse decoders · MTSD · Sensorium 2022 · Du et al. 2025</h3>

  <p>
    <a href="https://arxiv.org/abs/2612.24909"><img alt="arXiv 2612.24909" src="https://img.shields.io/badge/arXiv-2612.24909-b31b1b?style=for-the-badge"></a>
    <a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2a78d6?style=for-the-badge"></a>
    <a href="https://github.com/NeuroPlato/NeuroPlato"><img alt="Code on GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github"></a>
    <a href="https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/blob/main/LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-c0392b?style=for-the-badge"></a>
  </p>
</div>

Which image is this mouse looking at? These three models read the visual cortex of a mouse, from Neuropixels spikes or two-photon calcium imaging, and pick the seen image out of 100 or 500 candidates. Each was fine-tuned from [NeuroPlato](https://huggingface.co/NeuroPlato/neuroplato-base) on the training images of one mouse that joint pretraining had left out. They are the fully fine-tuned models of Fig. 5e in the [paper](https://arxiv.org/abs/2612.24909).

<table>
<tr>
<td align="center" width="33%"><h2>97.0%</h2>Sensorium 2022<br><sub>calcium imaging · 1 of 100 images · chance 1%</sub></td>
<td align="center" width="33%"><h2>92.8%</h2>Du et al. 2025<br><sub>calcium imaging · 1 of 500 images · chance 0.2%</sub></td>
<td align="center" width="33%"><h2>66.9%</h2>MTSD<br><sub>Neuropixels spikes · 1 of 100 images · chance 1%</sub></td>
</tr>
</table>

## Models

| Folder | Dataset | Signal | Held-out mouse | Training images | Test images | Top-1 | Top-5 | Top-1, single trial |
|:--|:--|:--|:--|--:|--:|--:|--:|--:|
| `Sens22/` | Sensorium 2022 | Two-photon calcium imaging | 23964, 8,098 neurons | 2,793 | 100 | **97.0%** | 100.0% | 67.4% |
| `Du25/` | Du et al. 2025 | Two-photon calcium imaging | FX20, 2,746 neurons | 33,097 | 500 | **92.8%** | 99.2% | 61.9% |
| `MTSD/` | Mouse THINGS Spiking Dataset | Neuropixels spikes | One mouse, 16 recordings | 1,760 | 100 | **66.9%** | 94.1% | 21.1% |

<sub>Top-1 and top-5: responses averaged over the repetitions of each test image. Single trial: one presentation at a time. MTSD: mean of the 16 recordings, from two visual areas on eight days; training images per recording.</sub>

## Against other methods

Top-1 on the same mouse, with the same training and test images.

| Method | Sens22, averaged | Sens22, single | Du25, averaged | Du25, single | MTSD, averaged | MTSD, single |
|:--|--:|--:|--:|--:|--:|--:|
| **NeuroPlato (fine-tuned)**, this repository | **97.0%** | **67.4%** | 92.8% | **61.9%** | 66.9% | **21.1%** |
| NeuroPlato (read-in only) | 92.0% | 62.9% | 86.2% | 53.3% | 46.8% | 12.8% |
| From scratch | 93.0% | 65.7% | **94.2%** | 59.8% | **67.5%** | 20.4% |
| Ridge (NeuroPlato) | 92.0% | 65.8% | 67.2% | 38.3% | 29.5% | 10.2% |
| Chance | 1.0% | 1.0% | 0.2% | 0.2% | 1.0% | 1.0% |

<sub>Read-in only: adaptation of the input mapping, all other weights fixed. From scratch: the same architecture trained on this mouse from random initialization. Ridge (NeuroPlato): ridge regression from the responses to NeuroPlato image embeddings.</sub>

## Quickstart

Reproduce the Sensorium 2022 and Du et al. 2025 results from the public recordings:

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git && cd NeuroPlato
python -m pip install ".[vision]" scipy
python examples/05_mouse_finetuned.py Sens22 --data /path/to/Sensorium2022
python examples/05_mouse_finetuned.py Du25 --data /path/to/du2025
```

<sub>The script reads the original files, computes the image features and prints the scores. On a CPU, in float32, it gives 97.0% and 93.2% top-1 (single trial 68.0% and 61.5%); the paper evaluates in mixed precision on a GPU.</sub>

| Model | Files | Source |
|:--|:--|:--|
| `Sens22` | `static23964-4-22-GrayImageNet-94c6ff995dac583098847cfecd43e7b6.zip` | [Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022) |
| `Du25` | `FX20_nat60k_2023_09_29.npz`, `nat60k_text16.mat` | [Janelia Figshare](https://doi.org/10.25378/janelia.28797638.v2) |

In Python:

```python
import neuroplato as npl
from neuroplato.calcium import static_input

model = npl.NeuroPlato.from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="Sens22", device="cuda")
source = model.source("sens22/mouse-23964")                   # Du25: "du25/mouse-FX20"
signal, valid = static_input(responses, source, groups)       # presentations x neurons -> images x neurons x 10 bins
z = model.embed_brain(signal, source, valid=valid)            # brain -> images x 1024
g = model.embed_image(grids, source.group)                    # image -> images x 1024
```

MTSD was recorded for the paper. Its recordings and unit descriptions are available from the corresponding authors; [docs/DATA.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md) describes the spike input.

## Files

| File | Size | Content |
|:--|--:|:--|
| `Sens22/`, `Du25/`, `MTSD/` `model.safetensors` | 1.08 GB each | Fine-tuned weights, 269.1M parameters |
| `config.json` in each folder | 2 KB | Architecture |
| `Sens22/unit_tables/`, `Du25/unit_tables/` | 29 MB, 10 MB | Learned weights of the individual neurons |
| `sources/` | 4 MB | Neuron positions, tuning fingerprints and response statistics of the two public recordings |
| `SHA256SUMS` | 1 KB | Checksums |

The frozen image encoder (OpenCLIP ViT-H/14 of [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)) is downloaded on first use.

<details>
<summary><b>Training and scope</b></summary>

- **Fine-tuning.** All weights of the neural encoder were trained; the image projection head stayed frozen. The learning rate was constant after a 500-step warm-up and reduced when validation accuracy stopped improving. The checkpoint with the best validation accuracy was kept.
- **Decoding only.** The models were fine-tuned without the detokenizer. To predict or convert responses, use [`neuroplato-base`](https://huggingface.co/NeuroPlato/neuroplato-base).
- **One mouse each.** Each model fits the neurons of its own mouse. For other animals, start from `neuroplato-base`.
- **Candidates.** The scores are identification among the test images of the dataset.
- For research on mouse vision only; not validated for any clinical or individual use.

**Earlier version.** The Sensorium 2022 decoder of arXiv v1 is kept under the tag [`v1`](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/tree/v1) and runs with the code of the same [tag](https://github.com/NeuroPlato/NeuroPlato/tree/v1): `MouseCalciumDecoder.from_pretrained(revision="v1")`.

</details>

## License and citation

Weights and code: [MIT + NO CLAUDE License (MITNC-1.0)](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/blob/main/LICENSE). The recordings are not redistributed; obtain them from their sources under their own terms.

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
