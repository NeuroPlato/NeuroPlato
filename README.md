<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="assets/neuroplato-wordmark.svg" width="455">
  </picture>

  <h3>A foundation model of visual brain activity across modalities and species</h3>

  <a href="https://github.com/NeuroPlato/neuroplato.github.io/blob/main/paper/NeuroPlato_arXiv_v1.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=flat-square"></a>
  <a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-page-1f6feb?style=flat-square"></a>
  <img alt="Weights: coming soon" src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-coming_soon-ffcc4d?style=flat-square">
  <img alt="Demo: coming soon" src="https://img.shields.io/badge/%F0%9F%A4%97_Demo-coming_soon-ffcc4d?style=flat-square">
  <br>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
  <a href="LICENSE"><img alt="Code: Apache 2.0" src="https://img.shields.io/badge/Code-Apache_2.0-2ea44f?style=flat-square"></a>
  <a href="#license-and-acknowledgements"><img alt="Weights: CC BY-NC 4.0 and Apache 2.0" src="https://img.shields.io/badge/Weights-CC_BY--NC_4.0_%2F_Apache_2.0-lightgrey?style=flat-square"></a>
  <a href="https://github.com/NeuroPlato/NeuroPlato/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/NeuroPlato/NeuroPlato/actions/workflows/ci.yml/badge.svg"></a>
  <br><br>
  <a href="https://github.com/NeuroPlato/neuroplato.github.io/blob/main/paper/NeuroPlato_arXiv_v1.pdf">Paper</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#demo">Demo</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a> ·
  <a href="docs/DATA.md">Data</a>
</div>

<a href="assets/neuroplato_still.png"><img src="assets/neuroplato.webp" width="100%" alt="EEG source estimates accompany the retrieval of a crab from 200 images. An image and a human MEG recording independently predict macaque activity. The MEG source estimates step through time."></a>

NeuroPlato puts images and brain recordings into one shared space. One model reads human **EEG, MEG and fMRI** and macaque **multi-unit activity (MUA) and local field potentials (LFP)**, and runs three tasks:

- **Decode** · find the seen image from a brain recording
- **Encode** · predict the response to an image
- **Convert** · predict one recording from another, also from human to macaque

## Highlights

- **One model, five signal types, two species.** Human EEG, MEG and fMRI and macaque MUA and LFP are mapped into one space shared with images, from 4.4 million trials across 12 datasets.
- **Visual decoding.** With repetition-averaged recordings, top-1 retrieval reaches **96.3%** on THINGS-EEG2 and **81.2%** on THINGS-MEG among 200 candidates, 26.5 and 19.8 percentage points above the strongest baselines in the paper.
- **Encoding and conversion.** The same model predicts responses to new images and converts recordings between individuals, modalities and species, including macaque MUA predicted from human EEG, MEG or fMRI without calibration in the target animal.
- **Scaling.** Retrieval error keeps falling with more training data and compute.

## News

- **2026-12** · Paper submitted to arXiv. Inference code, command line, local demo and offline replay are prepared in this repository. Weights follow with the public release.

| Component | Status |
|:--|:--|
| Inference package, command line, [examples](examples/), tests | In this repository |
| Offline replay and local demo | In this repository |
| Model weights | Coming with the public release ([planned checkpoints](#model)) |
| Training code | Planned after paper acceptance |

Image reconstruction and the mouse models are not part of this package.

## Quickstart

Python 3.10 or later:

```bash
python -m pip install ".[demo]"
```

Put a model bundle in `weights/`, or set `NEUROPLATO_REPO` to its directory ([layout](docs/MODEL_CARD.md#files)). No weights are bundled or downloaded. Without a bundle, open [demo/replay.html](demo/replay.html) in a browser.

```bash
neuroplato info
neuroplato examples
neuroplato decode things-eeg2/sub-01 --repetitions 1 --show 1
neuroplato encode things-meg/sub-01
neuroplato convert things-meg/sub-01 tvsd-mua/monkey-F
```

### In Python

```python
import neuroplato as npl
from neuroplato.data import load_example

model = npl.NeuroPlato.from_pretrained()
ex = load_example("things-eeg2/sub-01")
first = ex.trial_rep == 0
z = model.embed_brain(ex.trials[first], ex.source)
queries, labels = npl.pool(z, ex.trial_image[first])
ranks = npl.rank_of(queries, ex.gallery_z, labels)
print(f"{(ranks == 0).sum().item()} of {len(ranks)} correct")
```

With the validation bundle this prints `6 of 24 correct`. The same model also loads through `torch.hub.load("NeuroPlato/NeuroPlato", "neuroplato", repo=...)`. More: [decode](examples/01_decode.py), [encode](examples/02_encode.py), [convert](examples/03_convert.py), [your own images](examples/04_your_own_images.py) (needs `".[vision]"` and the frozen [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder), about 2.5 GB).

## Demo

```bash
neuroplato demo
```

Runs on your machine with a model bundle. EEG and MEG maps are [dSPM source estimates](docs/DATA.md#eeg-and-meg-source-estimates) on a template cortex, with limited spatial resolution.

| Decode · EEG to image | Convert · human MEG to macaque MUA |
|:--:|:--:|
| [![Decode tab with a ranked image gallery and an EEG source estimate on both hemispheres](assets/demo_decode.jpg)](assets/demo_decode.jpg) | [![Convert tab comparing predicted and measured macaque activity](assets/demo_convert.jpg)](assets/demo_convert.jpg) |

## Model

| Checkpoint | Training data | Parameters | Weights license | Status |
|:--|:--|--:|:--|:--|
| `neuroplato-base` | All 12 datasets of the paper | 91.7M | CC BY-NC 4.0 | Coming soon |
| `neuroplato-base-open` | Datasets whose terms allow commercial use | 91.7M | Apache 2.0 | Planned |

The base inference model has 91.7M parameters (366.9 MB). This excludes the frozen image encoder and the individual fMRI projections. Details are in the [model card](docs/MODEL_CARD.md).

<details>
<summary><strong>How the architecture connects the three tasks</strong></summary>

<img src="assets/fig/architecture.png" alt="Model architecture with sensor and temporal tokenization, attention, shared representations and read-outs" width="100%">

The neural tokenizer combines sensor geometry with a trial’s signal. A shared network maps each recording to a vector in the same space as the image tower. For retrieval, we average normalized trial vectors and rank the gallery by cosine similarity. For encoding and conversion, the generation head maps an image or brain embedding to a signal at each target sensor.

</details>

## Results

Top-1 image retrieval on held-out test images for individuals included in training, from the paper. Repeated presentations are averaged, and results average two training runs. The baseline column gives the strongest method reported in the paper for the same benchmark and condition.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results_dark.png">
  <img src="assets/fig/results_light.png" width="100%" alt="Top-1 retrieval accuracy of NeuroPlato against the strongest baseline in the paper: THINGS-EEG2 96.3% vs 69.8% (UBP projector), THINGS-MEG 81.2% vs 61.4% (ATM-S), THINGS-fMRI 90.8% vs 39.7% (UBP projector), THINGS-EEG2 single trial 34.0% vs 16.6% (Universal Brain Model).">
</picture>

| Benchmark | Individuals | Candidates | Chance | NeuroPlato | Strongest baseline |
|:--|--:|--:|--:|--:|:--|
| THINGS-EEG2 | 10 | 200 | 0.5% | **96.3%** | 69.8% (UBP projector) |
| THINGS-MEG | 4 | 200 | 0.5% | **81.2%** | 61.4% (ATM-S) |
| THINGS-fMRI | 3 | 100 | 1.0% | **90.8%** | 39.7% (UBP projector) |
| TVSD MUA | 2 | 100 | 1.0% | **99.5%** | see paper, Fig. 2b |
| TVSD LFP | 2 | 100 | 1.0% | **99.8%** | see paper, Fig. 2b |

- **Single trials.** On THINGS-EEG2, single-trial top-1 accuracy among 200 candidates is **34.0%**, against 16.6% for the best baseline, the Universal Brain Model (released Base checkpoint, trained with its NeuralBench decoding pipeline).
- **New individuals.** For participants absent from training, THINGS-EEG2 retrieval is **25.9%** (chance 0.5%), with model weights unchanged.

## Tests

```bash
python -m pip install ".[dev]"
python -m pytest -q
```

Unit tests run without weights. With a validation bundle, reference tests also compare the outputs with saved research outputs for all five signal types.

| Symptom | What to check |
|:--|:--|
| `No model bundle configured` | `weights/config.json` exists, or pass a bundle with `neuroplato --repo … info` |
| An example file is missing | The [example index](docs/DATA.md#example-recordings); model and data versions match |
| Conversion reports no shared test images | Use THINGS-MEG and TVSD; THINGS-EEG2 has a different test set |

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

## Authors and citation

**Dongyang Li**<sup>1,3,4</sup> · **Fan Ye**<sup>1,3,4</sup> · **Liyuan Wang**<sup>2,3,&#42;</sup> · **Xiaoxuan Jia**<sup>1,3,4,&#42;</sup>

1. Center for Life Sciences and Artificial Intelligence, School of Life Sciences, Tsinghua University, Beijing, China
2. Department of Psychological and Cognitive Sciences, Tsinghua University, Beijing, China
3. IDG/McGovern Institute for Brain Research, Tsinghua University, Beijing, China
4. Tsinghua-Peking Center for Life Sciences, Tsinghua University, Beijing, China

<sup>&#42;</sup> Corresponding authors are **Liyuan Wang** and **Xiaoxuan Jia**.

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Wang, Liyuan and Jia, Xiaoxuan},
  journal = {arXiv preprint},
  year    = {2026}
}
```

The arXiv number will be added when the paper is announced. GitHub's **Cite this repository** button uses [CITATION.cff](CITATION.cff).

## License and acknowledgements

Code: [Apache 2.0](LICENSE). Weights are planned in two tracks: `neuroplato-base`, trained on all datasets of the paper, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), because some training datasets restrict commercial use; and `neuroplato-base-open`, trained only on datasets whose terms allow it, under Apache 2.0. Data, pictures and third-party components keep their [own terms](docs/DATA.md#sources-and-terms).

We thank the participants and teams behind THINGS, THINGSplus, THINGS-EEG2, THINGS-data, TVSD and the other datasets listed in the data guide, and the developers of OpenCLIP, IP-Adapter, PyTorch, Hugging Face and Gradio.
