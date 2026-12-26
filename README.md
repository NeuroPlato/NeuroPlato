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
  <p>
    <sup>1</sup>Center for Life Sciences and Artificial Intelligence, School of Life Sciences, Tsinghua University<br>
    <sup>2</sup>Department of Psychological and Cognitive Sciences, Tsinghua University<br>
    <sup>3</sup>IDG/McGovern Institute for Brain Research, Tsinghua University<br>
    <sup>4</sup>Tsinghua-Peking Center for Life Sciences, Tsinghua University, Beijing, China<br>
    <sup>&#42;</sup>Corresponding authors
  </p>

  <p>
    <a href="https://arxiv.org/abs/2612.24909"><img alt="arXiv 2612.24909" src="https://img.shields.io/badge/arXiv-2612.24909-b31b1b?style=for-the-badge"></a>&nbsp;<a href="https://neuroplato.github.io"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2a78d6?style=for-the-badge"></a>&nbsp;<a href="https://huggingface.co/NeuroPlato"><img alt="All model weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-All_models-ffcc4d?style=for-the-badge"></a>&nbsp;<a href="https://huggingface.co/spaces/NeuroPlato/NeuroPlato"><img alt="Demo on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97_Demo-Live-ffcc4d?style=for-the-badge"></a>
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

<a href="assets/neuroplato_still.png"><img src="assets/neuroplato.webp" width="100%" alt="EEG source estimates at 100 to 120 ms, strongest in occipital visual cortex, accompany the retrieval of bok choy from 200 images as presentations are averaged. An image and a human MEG recording, whose source estimate at 40 to 60 ms is strongest in visual cortex, independently predict macaque activity."></a>

<h3 align="center">One model · 7 brain signals · 3 species · 3 tasks</h3>

## News

- **2026-12** · 📄 Paper on [arXiv](https://arxiv.org/abs/2612.24909) · 🎮 [live demo](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) · 🧰 inference code and CLI here · 🤗 [weights](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1) of the arXiv v1 model

## Highlights

<img src="assets/fig/overview_data_tasks.png" width="100%" alt="Training data of 119k natural images and 4.4M trials across EEG, MEG, fMRI, MUA and LFP, mapped into one shared space for decoding, encoding and conversion">

- 🧠 **7 signals, 3 species, 1 model.** Human EEG · MEG · fMRI, macaque MUA · LFP, mouse calcium imaging · Neuropixels spikes.
- 🎯 **96.3% from EEG.** Picks the seen image out of 200. Up to **99.8%** in macaque.
- 🐭 **Mouse vision, decoded.** **92.2%** from calcium imaging, and the images and videos a mouse saw, reconstructed.
- 🔁 **Brain → image, image → brain, human → macaque.** One set of weights does all three.
- 📈 **Power-law scaling.** More compute, lower error, on every benchmark.

## Results

### Decoding at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results_dark.png">
  <img src="assets/fig/results_light.png" width="100%" alt="Top-1 image retrieval: EEG 96.3% (THINGS-EEG2, 1 of 200 images), MEG 81.2% (THINGS-MEG, 1 of 200), fMRI 90.8% (THINGS-fMRI, 1 of 100), macaque MUA 99.5% and LFP 99.8% (TVSD, 1 of 100).">
</picture>

<sub>Top-1 retrieval on held-out images · human and macaque: repetitions averaged, mean of two training runs · mouse: fine-tuned on each data set</sub>

| Benchmark | Signal | Individuals | Candidates | Chance | Top-1 |
|:--|:--|--:|--:|--:|--:|
| THINGS-EEG2 | Human EEG | 10 | 200 | 0.5% | **96.3%** |
| THINGS-MEG | Human MEG | 4 | 200 | 0.5% | **81.2%** |
| THINGS-fMRI | Human fMRI | 3 | 100 | 1.0% | **90.8%** |
| TVSD | Macaque MUA | 2 | 100 | 1.0% | **99.5%** |
| TVSD | Macaque LFP | 2 | 100 | 1.0% | **99.8%** |
| Sensorium 2022 | Mouse calcium imaging | 5 | 100 | 1.0% | **92.2%** |
| MTSD | Mouse Neuropixels spikes | 10 | 100 | 1.0% | **42.6%** |
| Sensorium 2023 | Mouse calcium imaging, video | 10 | 48–312 clips | ≤ 2.1% | **37.3%** |

**34.0%** from a *single* EEG trial · **25.9%** for EEG participants never seen in training · chance 0.5%

### Brain → image

<img src="assets/fig/decoding_examples.png" width="100%" alt="For each signal type, a seen image, the recorded activity over time and across sensors, and the five nearest candidate images in the shared space, with the seen image ranked first">

<sub>Seen image outlined · reconstruction shown for illustration, not part of this package</sub>

### What a mouse sees

<img src="assets/fig/mouse_images.jpg" width="100%" alt="Six greyscale natural images seen by a mouse, the reconstructions NeuroPlato makes from calcium imaging, and the reconstructions of encoder inversion (Cobos et al. 2022)">

<p align="center"><img src="assets/fig/mouse_video.webp" width="72%" alt="Six one-second video clips seen by a mouse, the videos NeuroPlato reconstructs from calcium imaging, and the reconstructions of Bauer et al. 2025, played in sync"></p>

<p><sub>Calcium imaging of one mouse · six of its 500 test images · images: Du et al. 2025 (CC BY 4.0) · encoder inversion: Cobos et al. 2022, uniform grey where it does not reconstruct<br>
videos: Sensorium 2023 test clips · Bauer et al. 2025: our rerun of their seven-model ensemble · white outline: the region they reconstruct (14.2% of the frame)</sub></p>

### Image → brain

<img src="assets/fig/encoding_examples.png" width="100%" alt="Predicted and measured responses to held-out images for EEG, MEG, fMRI, macaque MUA and LFP, as sensor maps and time courses">

<sub>Predicted from the image alone vs. measured · held-out images</sub>

### Scaling

<img src="assets/fig/scaling_compute.png" width="100%" alt="Validation error against training compute for four model sizes, with Pareto frontiers following power laws for all data sets and for each benchmark">

<sub>3M → 161M parameters · the compute frontier follows a power law on every benchmark</sub>

👉 Full encoding and conversion results: [paper](https://arxiv.org/abs/2612.24909) · [project page](https://neuroplato.github.io)

## Model zoo

| Model | Reads | Tasks | Size | Download |
|:--|:--|:--|--:|:--|
| 🧠 **NeuroPlato Base**<br><sub>arXiv v1 · all 12 datasets</sub> | **Human** EEG · MEG · fMRI<br>**Macaque** multi-unit · LFP | Decoding<br>Encoding<br>Conversion | 91.7M | [🤗 Weights](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1)<br>[📄 Model card](docs/MODEL_CARD.md) |
| 🧠 **NeuroPlato-XM**<br><sub>cross-view fusion · adds mouse spikes and calcium imaging</sub> | **Human** EEG · MEG · fMRI<br>**Macaque** multi-unit · LFP<br>**Mouse** Neuropixels spikes · calcium imaging | Decoding<br>Encoding<br>Conversion<br>Cross-view fusion | 249.8M | [🤗 Weights](https://huggingface.co/NeuroPlato/neuroplato-xm)<br>[📄 Model card](docs/MODEL_CARD_XM.md) |
| 🐭 **Mouse decoder**<br><sub>Sensorium 2022 · Fig. 5</sub> | **Mouse** V1 calcium imaging | Image identification<br><sub>92.2% top-1 of 100</sub> | 76.6M | [🤗 Weights](https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022)<br>[📄 Model card](docs/MODEL_CARD_MOUSE.md) |

<sub>All weights are released under the MIT + NO CLAUDE License (MITNC-1.0). Size of the base model and of NeuroPlato-XM excludes the frozen image encoder, the per-subject fMRI projections and the per-neuron calcium tables; size of the mouse decoder counts every stored value, including its image tower. Load with `npl.NeuroPlato.from_pretrained()` or `MouseCalciumDecoder.from_pretrained()`.</sub>

## Quickstart

### Installation

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git
cd NeuroPlato
python -m pip install ".[demo]"     # Python 3.10 or later
```

`from_pretrained()` downloads the [weights](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1) (about 1 GB with examples) from Hugging Face on first use. For a local copy, use `weights/` or `NEUROPLATO_REPO` ([layout](docs/MODEL_CARD.md#files)). Offline replay without weights: [demo/replay.html](demo/replay.html).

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

More: [decode](examples/01_decode.py), [encode](examples/02_encode.py), [convert](examples/03_convert.py), [your own images](examples/04_your_own_images.py) (needs `".[vision]"` + the [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)).

**Mouse calcium imaging (Sensorium 2022).** [`examples/05_mouse_sensorium2022.py`](examples/05_mouse_sensorium2022.py) reproduces the 92.2 % of Fig. 5 from the [official data](https://gin.g-node.org/cajal/Sensorium2022) with the released decoder ([model card](docs/MODEL_CARD_MOUSE.md)).

### Loading with `torch.hub`

```python
import torch
model = torch.hub.load("NeuroPlato/NeuroPlato", "neuroplato", repo="path/to/bundle")
```

## Interactive demo

🎮 **Try it in your browser: [huggingface.co/spaces/NeuroPlato/NeuroPlato](https://huggingface.co/spaces/NeuroPlato/NeuroPlato)** · or run it locally:

```bash
neuroplato demo
```

<sub>Browser demo · EEG and MEG as [dSPM source estimates](docs/DATA.md#eeg-and-meg-source-estimates) on a template cortex · `neuroplato demo` runs the same three tasks locally</sub>

| Decode · Brain → Image | Encode · Image → Brain | Convert · Brain → Brain |
|:--:|:--:|:--:|
| [![Decode tab: EEG ranks the seen gorilla first of 200 images; the EEG source estimate at 90 ms is strongest in early visual cortex](assets/demo_decode.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) | [![Encode tab: predicted and measured EEG source estimates for an image of meatloaf at 100 to 120 ms, both strongest in occipital visual cortex](assets/demo_encode.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) | [![Convert tab: macaque multi-unit activity predicted from human MEG next to the measured activity, 60 to 70 ms after image onset](assets/demo_convert.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) |

## Architecture

<img src="assets/fig/architecture.png" width="100%" alt="Architecture: a sensor embedding of the sensor descriptors conditions one tokenizer per neural modality; eight blocks of multimodal self-attention and projection heads lead to the shared space, which a frozen vision transformer with a projection head also reaches from the image; a source-mixing detokenizer leads back to any target recording, and a neural conditioner with a frozen diffusion model to images">

<sub>Paper Fig. 1c · sensor-aware tokenizers → shared multimodal self-attention → one space with images → source-mixing detokenizer to any sensor, neural conditioner + diffusion model to images</sub>

## Release status

| Component | Status |
|:--|:--|
| Inference package, command line, [examples](examples/), tests | ✅ Available |
| Offline replay and local demo | ✅ Available |
| Model weights | ✅ [Hugging Face](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1) ([model zoo](#model-zoo)) |
| Mouse calcium decoder, Sensorium 2022 ([model card](docs/MODEL_CARD_MOUSE.md)) | ✅ [Hugging Face](https://huggingface.co/NeuroPlato/neuroplato-mouse-sensorium2022) · [example](examples/05_mouse_sensorium2022.py) |
| Other mouse models (Neuropixels, Du et al. 2025, Sensorium 2023 video) | 🔜 After the public release |
| Hosted demo | ✅ [Hugging Face](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) |
| Training code | 🗓️ After paper acceptance |

<sub>Image and video reconstruction and the other mouse models are described in the paper and are not part of this package yet.</sub>

<details>
<summary><b>Tests and troubleshooting</b></summary>

```bash
python -m pip install ".[dev]"
python -m pytest -q
```

Unit tests run without weights. With `NEUROPLATO_REPO=NeuroPlato/neuroplato-base` (or a local copy), reference tests also compare the outputs with saved research outputs for all five signal types.

| Symptom | What to check |
|:--|:--|
| Download from Hugging Face fails | Network access to huggingface.co, or a local copy via `weights/` or `neuroplato --repo … info` |
| An example file is missing | The [example index](docs/DATA.md#example-recordings); model and data versions match |
| Conversion reports no shared test images | Use THINGS-MEG and TVSD; THINGS-EEG2 has a different test set |

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the [changelog](CHANGELOG.md).

</details>

## Citation

```bibtex
@article{neuroplato,
  title   = {A foundation model of visual brain activity across modalities and species},
  author  = {Li, Dongyang and Ye, Fan and Wang, Liyuan and Jia, Xiaoxuan},
  journal = {arXiv preprint arXiv:2612.24909},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.24909}
}
```

<sub>Also via GitHub's **Cite this repository**</sub>

## License

- **Code** · [MIT + NO CLAUDE (MITNC-1.0)](LICENSE)
- **Weights** · [MIT + NO CLAUDE (MITNC-1.0)](LICENSE), same as the code
- **Data and pictures** · their [own terms](docs/DATA.md#sources-and-terms)

## Acknowledgements

Thanks to the participants and teams behind THINGS, THINGSplus, THINGS-EEG2, THINGS-data, TVSD, Sensorium 2022 and 2023, Du et al. 2025, the Allen Brain Observatory and [all other datasets](docs/DATA.md), and to OpenCLIP, IP-Adapter, PyTorch, Hugging Face and Gradio.
