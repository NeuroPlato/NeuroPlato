<div align="center">
  <img src="https://neuroplato.github.io/assets/logo/neuroplato-logo.svg" alt="NeuroPlato" width="360">

  <h3>Fine-tuned mouse decoders for five datasets</h3>

  <p>
    <a href="https://arxiv.org/abs/2612.24909"><img alt="arXiv 2612.24909" src="https://img.shields.io/badge/arXiv-2612.24909-b31b1b?style=for-the-badge"></a>
    <a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2a78d6?style=for-the-badge"></a>
    <a href="https://github.com/NeuroPlato/NeuroPlato"><img alt="Code on GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?style=for-the-badge&logo=github"></a>
    <a href="https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/blob/main/LICENSE"><img alt="License MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-c0392b?style=for-the-badge"></a>
  </p>
</div>

Which image is this mouse looking at? These models read the visual system of a mouse, from Neuropixels spikes or two-photon calcium imaging, and pick the seen image or video segment out of the candidates. All were fine-tuned from [NeuroPlato](https://huggingface.co/NeuroPlato/neuroplato-base) and are the fully fine-tuned models of the [paper](https://arxiv.org/abs/2612.24909):

- **One held-out mouse** (Fig. 5e): `Sens22`, `Du25` and `MTSD`, each fine-tuned on a mouse that joint pretraining had left out.
- **A new dataset** (Fig. 5d): `AllenVC` and `Sens23`, fine-tuned on datasets that are not part of joint pretraining.

<table>
<tr>
<td align="center" width="33%"><h2>97.0%</h2>Sensorium 2022<br><sub>calcium imaging · 1 of 100 images · chance 1%</sub></td>
<td align="center" width="33%"><h2>92.8%</h2>Du et al. 2025<br><sub>calcium imaging · 1 of 500 images · chance 0.2%</sub></td>
<td align="center" width="33%"><h2>66.9%</h2>MTSD<br><sub>Neuropixels spikes · 1 of 100 images · chance 1%</sub></td>
</tr>
</table>

## Models

### One held-out mouse

| Folder | Signal | Held-out mouse | Training images | Test images | Top-1 | Top-5 | Single trial |
|:--|:--|:--|--:|--:|--:|--:|--:|
| `Sens22/` | Calcium imaging | 23964, 8,098 neurons | 2,793 | 100 | **97.0%** | 100.0% | 67.4% |
| `Du25/` | Calcium imaging | FX20, 2,746 neurons | 33,097 | 500 | **92.8%** | 99.2% | 61.9% |
| `MTSD/` | Neuropixels spikes | One mouse, 16 recordings | 1,760 | 100 | **66.9%** | 94.1% | 21.1% |

<sub>Sens22: Sensorium 2022 · Du25: Du et al. 2025 · MTSD: Mouse THINGS Spiking Dataset. Top-1 and top-5: responses averaged over the repetitions of each test image. Single trial: top-1 from one presentation at a time. MTSD: mean of the 16 recordings, from two visual areas on eight days; training images per recording.</sub>

### A new dataset

| Folder | Signal | Mice | Training images | Test images | Top-1 | Top-5 | Single trial |
|:--|:--|:--|--:|--:|--:|--:|--:|
| `AllenVC/` | Neuropixels spikes | 24 | 89–90 | 19–20 | **52.9%** | 90.4% | 27.7% |
| `Sens23/` | Calcium imaging | 8 | 2,528–2,720 | 48–312 | **41.7%** | 78.9% | 34.2% |

<sub>AllenVC: Allen Visual Coding Neuropixels, natural scenes, one session per mouse; six models (`fold0` to `fold5`), one per image fold, so that each of the 118 images is tested once; scores are means over sessions and folds. Sens23: Sensorium 2023, natural video, 63,236 neurons; the images are segments of 1 s; training segments per mouse. The mice were part of fine-tuning; the test images and segments were not.</sub>

## Against other methods

### One held-out mouse

Top-1 on the same mouse, with the same training and test images.

| Method | Sens22, averaged | Sens22, single | Du25, averaged | Du25, single | MTSD, averaged | MTSD, single |
|:--|--:|--:|--:|--:|--:|--:|
| **NeuroPlato (fine-tuned)**, this repository | **97.0%** | **67.4%** | 92.8% | **61.9%** | 66.9% | **21.1%** |
| NeuroPlato (read-in only) | 92.0% | 62.9% | 86.2% | 53.3% | 46.8% | 12.8% |
| From scratch | 93.0% | 65.7% | **94.2%** | 59.8% | **67.5%** | 20.4% |
| Ridge (NeuroPlato) | 92.0% | 65.8% | 67.2% | 38.3% | 29.5% | 10.2% |
| Chance | 1.0% | 1.0% | 0.2% | 0.2% | 1.0% | 1.0% |

<sub>Read-in only: adaptation of the input mapping, all other weights fixed. From scratch: the same architecture trained on this mouse from random initialization. Ridge (NeuroPlato): ridge regression from the responses to NeuroPlato image embeddings.</sub>

### A new dataset

Top-1 on the same recordings, with the same training and test images.

| Method | Allen VC, averaged | Allen VC, single | Sens23, averaged | Sens23, single |
|:--|--:|--:|--:|--:|
| NeuroPlato, this repository | 52.9% | 27.7% | **41.7%** | **34.2%** |
| Ridge (NeuroPlato) | 68.5% | 39.9% | 30.1% | 27.0% |
| Ridge (DINOv2) | **74.1%** | **41.3%** | – | – |
| Ridge (OpenCLIP) | 62.0% | 34.9% | – | – |
| Ridge (AlexNet) | 63.4% | 35.9% | 16.6% | 14.1% |
| Ridge (CORnet-S) | 57.8% | 33.0% | – | – |
| Chance | 5.1% | 5.1% | 1.2% | 1.2% |

<sub>Ridge: ridge regression from the responses to the image features named in parentheses. Supplementary table on image and video retrieval from mouse recordings in the paper.</sub>

## Quickstart

Reproduce the results of the four public datasets from the original recordings:

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git && cd NeuroPlato
python -m pip install ".[vision]" scipy h5py
python examples/05_mouse_finetuned.py Sens22 --data /path/to/Sensorium2022
python examples/05_mouse_finetuned.py Du25 --data /path/to/du2025
python examples/06_mouse_datasets.py AllenVC --data /path/to/ecephys_cache_dir   # one fold: --folds 0
python examples/06_mouse_datasets.py Sens23 --data /path/to/Sensorium2023         # one mouse: --only 29156
```

<sub>The scripts read the original files, compute the image features and print the scores. On a CPU, in float32, Sens22 and Du25 give 97.0% and 93.2% top-1 (single trial 68.0% and 61.5%); the paper evaluates in mixed precision on a GPU. Use a GPU for `AllenVC` and `Sens23`.</sub>

| Model | Files | Source |
|:--|:--|:--|
| `Sens22` | `static23964-4-22-GrayImageNet-94c6ff995dac583098847cfecd43e7b6.zip` | [Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022) |
| `Du25` | `FX20_nat60k_2023_09_29.npz`, `nat60k_text16.mat` | [Janelia Figshare](https://doi.org/10.25378/janelia.28797638.v2) |
| `AllenVC` | `session_<id>/session_<id>.nwb` of the 24 sessions, `natural_scene_templates/` | [AllenSDK cache, Visual Coding – Neuropixels](https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html) |
| `Sens23` | `dynamic<mouse>-*` folders of the eight mice | [Sensorium 2023](https://gin.g-node.org/pollytur/sensorium_2023_dataset) (29515, 29623, 29647, 29712) and its [previous release](https://gin.g-node.org/pollytur/sensorium_2023_data) (29156, 29228, 29234, 29513) |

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

Spike counts and video segments have their own input functions:

```python
from neuroplato.spikes import count_input
from neuroplato.calcium import video_input

model = npl.NeuroPlato.from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="AllenVC/fold0")
source = model.source("allen-vc/fold0/session-715093703")
z = model.embed_brain(count_input(counts, source, groups), source)     # presentations x units x 20 bins of 10 ms

model = npl.NeuroPlato.from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="Sens23")
source = model.source("sens23/mouse-29156")
signal, valid = video_input(segments, source, groups)                  # segments x neurons x 10 bins of 100 ms
z = model.embed_brain(signal, source, valid=valid)
```

`model.sources()` lists all recordings of the repository.

MTSD was recorded for the paper. Its recordings and unit descriptions are available from the corresponding authors; [docs/DATA.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md) describes the spike input.

## Files

| File | Size | Content |
|:--|--:|:--|
| `model.safetensors` in `Sens22/`, `Du25/`, `MTSD/`, `AllenVC/fold0/` … `fold5/`, `Sens23/` | 1.08 GB each | Fine-tuned weights, 269.1M parameters |
| `config.json` in each folder | 2 KB | Architecture |
| `unit_tables/` in `Sens22/`, `Du25/`, `Sens23/` | 10–220 MB | Learned weights of the individual neurons |
| `sources/` | 45 MB | Positions, tuning fingerprints and response statistics of the neurons in the public recordings |
| `SHA256SUMS` | 1 KB | Checksums |

The frozen image encoder (OpenCLIP ViT-H/14 of [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)) is downloaded on first use.

<details>
<summary><b>Training and scope</b></summary>

- **Fine-tuning.** All weights of the neural encoder were trained. The learning rate was constant after a 500-step warm-up and reduced when validation accuracy stopped improving. The checkpoint with the best validation accuracy was kept.
- **Decoding only.** The models were fine-tuned without the detokenizer. To predict or convert responses, use [`neuroplato-base`](https://huggingface.co/NeuroPlato/neuroplato-base).
- **Joint training of `AllenVC`.** These models were fine-tuned on Allen VC together with MTSD. Tuning fingerprints and response statistics come from the training images of each fold.
- **Which mice.** Each model fits the neurons of the recordings listed in `sources/`. For other animals, start from `neuroplato-base`.
- **Candidates.** The scores are identification among the test images of the dataset.
- For research on mouse vision only; not validated for any clinical or individual use.

**Earlier version.** The Sensorium 2022 decoder of arXiv v1 is kept under the tag [`v1`](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/tree/v1) and runs with the code of the same [tag](https://github.com/NeuroPlato/NeuroPlato/tree/v1): `MouseCalciumDecoder.from_pretrained(revision="v1")`.

</details>

## License and citation

Weights and code: [MIT + NO CLAUDE License (MITNC-1.0)](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned/blob/main/LICENSE). The recordings are not redistributed; obtain them from their sources under their own terms.

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Zhangren, Zimo and Zhou, Ying and Wang, Liyuan and Jia, Xiaoxuan},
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

@article{siegle2021allen,
  title   = {Survey of spiking in the mouse visual system reveals functional hierarchy},
  author  = {Siegle, Joshua H. and others},
  journal = {Nature},
  volume  = {592},
  pages   = {86--92},
  year    = {2021}
}

@inproceedings{turishcheva2023sensorium,
  title     = {Retrospective for the {Dynamic Sensorium Competition} for predicting large-scale mouse primary visual cortex activity from videos},
  author    = {Turishcheva, Polina and others},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  year      = {2024}
}
```
