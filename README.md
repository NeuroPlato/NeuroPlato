<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="assets/neuroplato-wordmark.svg" width="455">
  </picture>

  <h3>A foundation model of visual brain activity across modalities and species</h3>

  <p>
    <b>Dongyang Li</b><sup>1,3,4</sup> &nbsp;·&nbsp;
    <b>Fan Ye</b><sup>1,3,4</sup> &nbsp;·&nbsp;
    <b>Liyuan Wang</b><sup>2,3,&#42;</sup> &nbsp;·&nbsp;
    <b>Xiaoxuan Jia</b><sup>1,3,4,&#42;</sup>
  </p>
  <p><sub>
    <sup>1</sup>Center for Life Sciences and Artificial Intelligence, School of Life Sciences, Tsinghua University<br>
    <sup>2</sup>Department of Psychological and Cognitive Sciences, Tsinghua University<br>
    <sup>3</sup>IDG/McGovern Institute for Brain Research, Tsinghua University<br>
    <sup>4</sup>Tsinghua-Peking Center for Life Sciences, Tsinghua University, Beijing, China<br>
    <sup>&#42;</sup>Corresponding authors
  </sub></p>

  <p>
    <a href="https://github.com/NeuroPlato/neuroplato.github.io/blob/main/paper/NeuroPlato_arXiv_v1.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge"></a>&nbsp;<a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2a78d6?style=for-the-badge"></a>&nbsp;<img alt="Weights: coming soon" src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-coming_soon-ffcc4d?style=for-the-badge">&nbsp;<img alt="Demo: coming soon" src="https://img.shields.io/badge/%F0%9F%A4%97_Demo-coming_soon-ffcc4d?style=for-the-badge">
  </p>

  <p>
    <a href="#results">Results</a> ·
    <a href="#model-zoo">Model zoo</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#interactive-demo">Demo</a> ·
    <a href="docs/MODEL_CARD.md">Model card</a> ·
    <a href="docs/DATA.md">Data</a> ·
    <a href="#citation">Citation</a>
  </p>
</div>

<a href="assets/neuroplato_still.png"><img src="assets/neuroplato.webp" width="100%" alt="EEG source estimates accompany the retrieval of a crab from 200 images. An image and a human MEG recording independently predict macaque activity. The MEG source estimates step through time."></a>

**NeuroPlato** puts images and brain recordings into one shared space. A single network reads human **EEG, MEG and fMRI** and macaque **multi-unit activity (MUA) and local field potentials (LFP)**, and runs three tasks with the same weights:

| 🧠 → 🖼️ &nbsp; **Decode** | 🖼️ → 🧠 &nbsp; **Encode** | 🧠 → 🧠 &nbsp; **Convert** |
|:--|:--|:--|
| Find the image a person or monkey saw, from one recording | Predict the response of every sensor to a new image | Predict one recording from another: across individuals, modalities and from human to macaque |

## News

- **2026-12** · Paper submitted to arXiv. Inference code, command line, local demo and offline replay are available in this repository; weights follow with the public release.

## Highlights

<img src="assets/fig/overview_data_tasks.png" width="100%" alt="Training data of 119k natural images and 4.4M trials across EEG, MEG, fMRI, MUA and LFP, mapped into one shared space for decoding, encoding and conversion">

- **One model, five signal types, two species.** 4.4 million trials from 12 datasets and 119k natural images, from scalp EEG to intracortical recordings in macaque V1, V4 and IT.
- **Near-ceiling visual decoding.** From repetition-averaged recordings, NeuroPlato picks the seen image out of 200 candidates **96.3%** of the time from EEG and **81.2%** from MEG, and out of 100 candidates **90.8%** from fMRI and **99.5% / 99.8%** from macaque MUA / LFP.
- **Generative, not only discriminative.** The same weights predict sensor-level responses to new images and convert recordings between people, signal types and species, including macaque MUA predicted from human EEG, MEG or fMRI without calibration in the target animal.
- **Predictable scaling.** Validation error falls as a power law of training compute across datasets.

## Results

### Decoding at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results_dark.png">
  <img src="assets/fig/results_light.png" width="100%" alt="Top-1 image retrieval: EEG 96.3% (THINGS-EEG2, 1 of 200 images), MEG 81.2% (THINGS-MEG, 1 of 200), fMRI 90.8% (THINGS-fMRI, 1 of 100), macaque MUA 99.5% and LFP 99.8% (TVSD, 1 of 100).">
</picture>

<sub>Top-1 image retrieval on held-out test images for individuals included in training. Repeated presentations are averaged; values average two training runs.</sub>

| Benchmark | Signal | Individuals | Candidates | Chance | Top-1 |
|:--|:--|--:|--:|--:|--:|
| THINGS-EEG2 | Human EEG | 10 | 200 | 0.5% | **96.3%** |
| THINGS-MEG | Human MEG | 4 | 200 | 0.5% | **81.2%** |
| THINGS-fMRI | Human fMRI | 3 | 100 | 1.0% | **90.8%** |
| TVSD | Macaque MUA | 2 | 100 | 1.0% | **99.5%** |
| TVSD | Macaque LFP | 2 | 100 | 1.0% | **99.8%** |

- **Single trials.** From one EEG trial, top-1 retrieval on THINGS-EEG2 is **34.0%** among 200 candidates.
- **New individuals.** For THINGS-EEG2 participants absent from training, retrieval is **25.9%** (chance 0.5%) with the weights unchanged.

### Brain → image

<img src="assets/fig/decoding_examples.png" width="100%" alt="For each signal type, a seen image, the recorded activity over time and across sensors, and the five nearest candidate images in the shared space, with the seen image ranked first">

<sub>Each recording is embedded by the shared encoder and compared with every candidate image; the seen image is outlined. The reconstruction column illustrates a downstream use and is not part of this package.</sub>

### Image → brain

<img src="assets/fig/encoding_examples.png" width="100%" alt="Predicted and measured responses to held-out images for EEG, MEG, fMRI, macaque MUA and LFP, as sensor maps and time courses">

<sub>Responses predicted from the image alone, next to the measured responses, for held-out test images.</sub>

### Scaling

<img src="assets/fig/scaling_compute.png" width="100%" alt="Validation error against training compute for four model sizes, with Pareto frontiers following power laws for all data sets and for each benchmark">

<sub>Validation error against training compute for models from 3M to 161M parameters. The Pareto frontier follows a power law on every benchmark.</sub>

More results, including encoding and conversion scores on all datasets, are in the [paper](https://github.com/NeuroPlato/neuroplato.github.io/blob/main/paper/NeuroPlato_arXiv_v1.pdf) and on the [project page](https://neuroplato.github.io).

## Model zoo

| Checkpoint | Training data | Parameters | Weights license | Status |
|:--|:--|--:|:--|:--|
| `neuroplato-base` | All 12 datasets of the paper | 91.7M | CC BY-NC 4.0 | Coming soon |
| `neuroplato-base-open` | Datasets whose terms allow commercial use | 91.7M | Apache 2.0 | Planned |

Parameter counts exclude the frozen image encoder and the individual fMRI projections. File layout, intended use and limitations are in the [model card](docs/MODEL_CARD.md).

## Quickstart

### Installation

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git
cd NeuroPlato
python -m pip install ".[demo]"     # Python 3.10 or later
```

Put a model bundle in `weights/`, or set `NEUROPLATO_REPO` to its directory ([layout](docs/MODEL_CARD.md#files)). No weights are bundled or downloaded automatically. Without a bundle, open [demo/replay.html](demo/replay.html) in a browser for an offline replay.

### Command line

```bash
neuroplato info                                              # model and available sources
neuroplato examples                                          # bundled example recordings
neuroplato decode  things-eeg2/sub-01 --repetitions 1 --show 1
neuroplato encode  things-meg/sub-01
neuroplato convert things-meg/sub-01 tvsd-mua/monkey-F       # human MEG → macaque MUA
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

With the validation bundle this prints `6 of 24 correct`. More: [decode](examples/01_decode.py), [encode](examples/02_encode.py), [convert](examples/03_convert.py), [your own images](examples/04_your_own_images.py) (needs `".[vision]"` and the frozen [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder), about 2.5 GB).

### Loading with `torch.hub`

```python
import torch
model = torch.hub.load("NeuroPlato/NeuroPlato", "neuroplato", repo="path/to/bundle")
```

## Interactive demo

```bash
neuroplato demo
```

A local Gradio app with a model bundle. EEG and MEG maps are [dSPM source estimates](docs/DATA.md#eeg-and-meg-source-estimates) on a template cortex, with limited spatial resolution.

| Decode · EEG to image | Convert · human MEG to macaque MUA |
|:--:|:--:|
| [![Decode tab with a ranked image gallery and an EEG source estimate on both hemispheres](assets/demo_decode.jpg)](assets/demo_decode.jpg) | [![Convert tab comparing predicted and measured macaque activity](assets/demo_convert.jpg)](assets/demo_convert.jpg) |

## Architecture

<img src="assets/fig/architecture.png" width="100%" alt="Model architecture with sensor and temporal tokenization, attention, shared representations and read-outs">

A neural tokenizer combines sensor geometry with each trial's signal. A shared network maps every recording into the space of a frozen image encoder. Retrieval averages normalized trial vectors and ranks the gallery by cosine similarity; for encoding and conversion, a generation head maps an image or brain embedding to the signal at each target sensor.

## Release status

| Component | Status |
|:--|:--|
| Inference package, command line, [examples](examples/), tests | ✅ Available |
| Offline replay and local demo | ✅ Available |
| Model weights | 🔜 With the public release ([model zoo](#model-zoo)) |
| Hosted demo | 🔜 With the public release |
| Training code | 🗓️ After paper acceptance |

Image reconstruction and the mouse models are not part of this package.

<details>
<summary><b>Tests and troubleshooting</b></summary>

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

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

</details>

## Citation

If NeuroPlato is useful in your work, please cite:

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Wang, Liyuan and Jia, Xiaoxuan},
  journal = {arXiv preprint},
  year    = {2026}
}
```

The arXiv number will be added when the paper is announced. GitHub's **Cite this repository** button uses [CITATION.cff](CITATION.cff).

## License

Code is released under [Apache 2.0](LICENSE). Weights come in two tracks: `neuroplato-base`, trained on all datasets of the paper, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) because some training datasets restrict commercial use, and `neuroplato-base-open`, trained only on datasets whose terms allow it, under Apache 2.0. Data, pictures and third-party components keep their [own terms](docs/DATA.md#sources-and-terms).

## Acknowledgements

We thank the participants and teams behind THINGS, THINGSplus, THINGS-EEG2, THINGS-data, TVSD and the other datasets listed in the [data guide](docs/DATA.md), and the developers of OpenCLIP, IP-Adapter, PyTorch, Hugging Face and Gradio.
