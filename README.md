<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="assets/neuroplato-wordmark.svg" width="455">
  </picture>

  <h3>A foundation model of visual brain activity across modalities and species</h3>

  <p>
    <b>Dongyang Li</b><sup>1,3,4</sup> &nbsp;·&nbsp;
    <b>Fan Ye</b><sup>1,3,4</sup> &nbsp;·&nbsp;
    <b>Zimo Zhangren</b><sup>1,3,4</sup> &nbsp;·&nbsp;
    <b>Ying Zhou</b><sup>1,3,4</sup> &nbsp;·&nbsp;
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
    <sub>In the news</sub>&nbsp;&nbsp;<a href="https://mp.weixin.qq.com/s/ampTJaYJT4JbEDxstnb2Xw"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/press/jiqizhixin-dark.png"><img src="assets/press/jiqizhixin.png" height="28" align="middle" alt="机器之心 (Synced): article on NeuroPlato, in Chinese"></picture></a>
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

<a href="https://neuroplato.github.io"><img src="assets/neuroplato.webp" width="100%" alt="A solid turns in the middle and casts seven shadows, one for each recording type: human EEG, MEG and fMRI, macaque multi-unit activity and LFP, and mouse spikes and calcium imaging. Each shadow is filled with measured responses."></a>

<h3 align="center">One model · 7 brain signals · 3 species · 3 tasks</h3>

## News

- **2026-12-30** · 📰 Featured by [机器之心 (Synced)](https://mp.weixin.qq.com/s/ampTJaYJT4JbEDxstnb2Xw), in Chinese
- <details><summary><b>2026-12-28</b> · 📄 <b><a href="https://arxiv.org/abs/2612.24909v2">Paper v2</a></b> on arXiv: all seven signals trained together · <b>what's new</b></summary><ul>
  <li>🧠 <b>Seven signals, one backbone.</b> Mouse spikes and calcium imaging join human and macaque data.</li>
  <li>🔗 <b>Better encoding on THINGS-fMRI.</b> Image-to-brain prediction: 44.3% (fMRI only) → 63.5% (all signals).</li>
  <li>🐭 <b>Mouse spikes add to human MEG.</b> Top-1 image retrieval among 100 images: 69.8% → 77.9%.</li>
  </ul></details>
- **2026-12-26** · 📦 **Code and weights v2** in [four sizes](https://huggingface.co/NeuroPlato/neuroplato-base), with a [live demo](https://huggingface.co/spaces/NeuroPlato/NeuroPlato)
- **2026-12-16** · 🚀 First release of code and weights: [`v1`](https://github.com/NeuroPlato/NeuroPlato/tree/v1)
- **2026-12-15** · 📄 Paper on [arXiv](https://arxiv.org/abs/2612.24909)

## Highlights

<img src="assets/fig/overview_data_tasks.png" width="100%" alt="Training data of 189k images and 6.5M trials from 16 datasets across EEG, MEG, fMRI, MUA, LFP, spikes and calcium imaging, mapped into one shared space for decoding, encoding and conversion">

- 🧠 **7 signals, 3 species, 1 model.** Human EEG · MEG · fMRI, macaque multi-unit activity · LFP, mouse spikes · calcium imaging, pretrained jointly on 6.5 million trials from 16 datasets.
- 🎯 **Decoding.** 97.4% top-1 from human EEG among 200 images, 94.0% from fMRI and 100% from macaque multi-unit activity and LFP among 100.
- 🐭 **Mouse visual cortex.** 43.3% top-1 from Neuropixels spikes among 100 images and 38.5% from calcium imaging among 500.
- 🔁 **Encoding and conversion.** The same weights predict responses from images and convert recordings across individuals, modalities and species.
- 📈 **Scaling.** The lowest validation error at each compute budget falls approximately as a power law.

## Results

### Decoding at a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results_dark.png">
  <img src="assets/fig/results_light.png" width="100%" alt="Top-1 image retrieval: EEG 97.4% (THINGS-EEG2, 1 of 200 images), MEG 81.8% (THINGS-MEG, 1 of 200), fMRI 94.0% (THINGS-fMRI, 1 of 100), macaque MUA 100% and LFP 100% (TVSD, 1 of 100), mouse spikes 43.3% (MTSD, 1 of 100) and calcium imaging 38.5% (Du et al. 2025, 1 of 500).">
</picture>

<sub>Top-1 retrieval on held-out images · individuals included in training · human and macaque: repetitions averaged (NOD: each image shown once) · Allen Visual Coding and Sensorium 2023: fine-tuned on each dataset</sub>

| Benchmark | Signal | Individuals | Candidates | Chance | Top-1 |
|:--|:--|--:|--:|--:|--:|
| THINGS-EEG2 | Human EEG | 10 | 200 | 0.5% | **97.4%** |
| THINGS-EEG1 | Human EEG | 40 | 200 | 0.5% | **28.1%** |
| Alljoined-1.6M | Human EEG | 16 | 200 | 0.5% | **25.5%** |
| NOD | Human EEG | 19 | 206–412 | ≤&nbsp;0.49% | **5.1%** |
| THINGS-MEG | Human MEG | 4 | 200 | 0.5% | **81.8%** |
| NOD | Human MEG | 30 | 103–412 | ≤&nbsp;0.97% | **5.4%** |
| AVS | Human MEG | 4 | 964–990 | ≤&nbsp;0.10% | **2.7%** |
| THINGS-fMRI | Human fMRI | 3 | 100 | 1.0% | **94.0%** |
| NSD | Human fMRI | 4 | 300 | 0.33% | **97.4%** |
| LAION-fMRI | Human fMRI | 4 | 881 | 0.11% | **93.1%** |
| BOLD5000 | Human fMRI | 3 | 103 | 0.97% | **43.4%** |
| CNeuroMod-THINGS | Human fMRI | 3 | 1,554 | 0.06% | **38.5%** |
| NOD | Human fMRI | 29 | 103–412 | ≤&nbsp;0.97% | **10.5%** |
| CSD | Human fMRI | 5 | 543–549 | ≤&nbsp;0.18% | **2.7%** |
| TVSD | Macaque multi-unit activity | 2 | 100 | 1.0% | **100%** |
| TVSD | Macaque LFP | 2 | 100 | 1.0% | **100%** |
| MTSD | Mouse Neuropixels spikes | 9 | 100 | 1.0% | **43.3%** |
| Allen Visual Coding | Mouse Neuropixels spikes | 24 | 19–20 | ≤&nbsp;5.3% | **52.9%** |
| Sensorium 2022 | Mouse calcium imaging | 4 | 100 | 1.0% | **86.9%** |
| Du et al. 2025 | Mouse calcium imaging | 5 | 500 | 0.2% | **38.5%** |
| Sensorium 2023 | Mouse calcium imaging, video | 8 | 48–312 segments | ≤&nbsp;2.1% | **41.7%** |

<sub>AVS: Active Visual Semantics · CSD: Caption Scene Dataset · NOD: Natural Object Dataset · sources and terms: [docs/DATA.md](docs/DATA.md)</sub>

**35.8%** from single EEG trials · **26.2%** for EEG participants held out from training · chance 0.5%

### Brain → image

<img src="assets/fig/decoding_examples.png" width="100%" alt="For each signal type, a seen image, the recorded activity over time and across sensors, and the five nearest candidate images in the shared space, with the seen image ranked first">

<sub>Seen image outlined · reconstruction shown for illustration, not part of this package</sub>

### What a mouse sees

<img src="assets/fig/mouse_images.jpg" width="100%" alt="Six greyscale natural images seen by a mouse, the reconstructions NeuroPlato makes from calcium imaging, and the reconstructions of encoder inversion (Cobos et al. 2022)">

<p align="center"><img src="assets/fig/mouse_video.webp" width="72%" alt="Six video clips seen by mice, the videos NeuroPlato reconstructs from calcium imaging, and the reconstructions of Bauer25 (Bauer et al. 2025), played in sync"></p>

<p><sub>Calcium imaging · images: six of the 500 test images of one mouse, selected from Du et al. 2025 (CC BY 4.0) · encoder inversion: Cobos et al. 2022, uniform grey where it does not reconstruct<br>
videos: six selected Sensorium 2023 test clips of five mice · Bauer25 (Bauer et al. 2025): our rerun of their seven-model ensemble · white outline: the region they reconstruct (13–16% of the frame)</sub></p>

### Image → brain

<img src="assets/fig/encoding_examples.png" width="100%" alt="Predicted and measured responses to held-out images for EEG, MEG, fMRI, macaque MUA and LFP, as cortical maps and time courses">

<sub>Predicted from the image alone vs. measured · held-out images</sub>

### Scaling

<img src="assets/fig/scaling_compute.png" width="100%" alt="Validation error against training compute for four model sizes, with Pareto frontiers following power laws for all data sets and for each benchmark">

<sub>Four sizes, 14.5 to 515.0 million parameters of the neural encoder · mean of 19 dataset–modality combinations: the compute frontier follows a power law with an exponent of 0.06</sub>

👉 Full encoding and conversion results: [project page](https://neuroplato.github.io) · [paper](https://arxiv.org/abs/2612.24909)

## Model zoo

One model in four sizes. Every size reads all seven signals and runs decoding, encoding, conversion and cross-view fusion with one set of weights. Details: [model card](docs/MODEL_CARD.md).

| Model | Parameters | Width&nbsp;×&nbsp;blocks | Weights | Load with |
|:--|--:|:--:|:--|:--|
| **NeuroPlato&nbsp;XL** | 587.1M | 512&nbsp;×&nbsp;16 | [🤗&nbsp;2.35&nbsp;GB](https://huggingface.co/NeuroPlato/neuroplato-base/tree/main/XL) | `from_pretrained(size="XL")` |
| **NeuroPlato&nbsp;L**&nbsp;·&nbsp;default | 278.8M | 384&nbsp;×&nbsp;12 | [🤗&nbsp;1.12&nbsp;GB](https://huggingface.co/NeuroPlato/neuroplato-base) | `from_pretrained()` |
| **NeuroPlato&nbsp;M** | 113.9M | 256&nbsp;×&nbsp;8 | [🤗&nbsp;0.46&nbsp;GB](https://huggingface.co/NeuroPlato/neuroplato-base/tree/main/M) | `from_pretrained(size="M")` |
| **NeuroPlato&nbsp;S** | 49.4M | 128&nbsp;×&nbsp;6 | [🤗&nbsp;0.20&nbsp;GB](https://huggingface.co/NeuroPlato/neuroplato-base/tree/main/S) | `from_pretrained(size="S")` |

<sub>Parameters: without the frozen image encoder, the per-subject fMRI projections and the per-neuron calcium tables · XL does not predict mouse spikes · weights under the MIT + NO CLAUDE License (MITNC-1.0)</sub>

**Fine-tuned mouse decoders.** Models for held-out mice of MTSD, Sensorium 2022 and Du et al. 2025, and for Allen Visual Coding and Sensorium 2023: [🤗&nbsp;neuroplato-mouse-finetuned](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned) · `from_pretrained("NeuroPlato/neuroplato-mouse-finetuned", size="Sens22")` · [model card](docs/MODEL_CARD_MOUSE.md) · examples for [held-out mice](examples/05_mouse_finetuned.py) and [datasets](examples/06_mouse_datasets.py)

## Quickstart

### Installation

```bash
git clone https://github.com/NeuroPlato/NeuroPlato.git
cd NeuroPlato
python -m pip install ".[demo]"     # Python 3.10 or later
```

`from_pretrained()` downloads the [weights](https://huggingface.co/NeuroPlato/neuroplato-base) from Hugging Face on first use (1.1 GB; `size="XL"` 2.35 GB, `size="M"` 0.46 GB, `size="S"` 0.2 GB); examples are fetched when they are loaded. For a local copy, use `weights/` or `NEUROPLATO_REPO` ([layout](docs/MODEL_CARD.md#files)). Offline replay without weights: [demo/replay.html](demo/replay.html).

### Command line

```bash
neuroplato info                                              # model and available sources
neuroplato examples                                          # bundled example recordings
neuroplato decode  things-eeg2/sub-01 --repetitions 20       # EEG → image
neuroplato encode  things-meg/sub-01                         # image → MEG
neuroplato convert things-meg/sub-01 tvsd-mua/monkey-F       # human MEG → macaque multi-unit activity
neuroplato --size S decode things-eeg2/sub-01                # the smallest model
```

### In Python

```python
import neuroplato as npl
from neuroplato.data import load_example

model = npl.NeuroPlato.from_pretrained()
ex = load_example("things-eeg2/sub-01")
first = ex.trial_rep < 20                                     # 20 of 80 presentations per image
z = model.embed_brain(ex.trials[first], ex.source)
queries, labels = npl.pool(z, ex.trial_image[first])
ranks = npl.rank_of(queries, ex.gallery_z, labels)
print(f"{(ranks == 0).sum().item()} of {len(ranks)} correct")
```

More: [decode](examples/01_decode.py), [encode](examples/02_encode.py), [convert](examples/03_convert.py), [your own images](examples/04_your_own_images.py) (needs `".[vision]"` + the [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder)).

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

<sub>Browser demo · EEG and MEG as [source estimates](docs/DATA.md#eeg-and-meg-source-estimates) on a template cortex · `neuroplato demo` runs the same three tasks locally</sub>

| Decode · Brain → Image | Encode · Image → Brain | Convert · Brain → Brain |
|:--:|:--:|:--:|
| [![Decode tab: EEG ranks the seen gorilla first of 200 images; the EEG source estimate is strongest in visual cortex](assets/demo_decode.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) | [![Encode tab: predicted and measured EEG source estimates for an image of meatloaf at 120 to 140 ms, both strongest in occipital visual cortex](assets/demo_encode.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) | [![Convert tab: macaque multi-unit activity predicted from human MEG next to the measured activity, 50 to 60 ms after image onset](assets/demo_convert.jpg)](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) |

## Architecture

<img src="assets/fig/architecture.png" width="100%" alt="Architecture: a sensor embedding of the sensor descriptors conditions one tokenizer per neural modality; twelve blocks of multimodal self-attention and projection heads lead to the shared space, which a frozen vision transformer with a projection head also reaches from the image; a source-mixing detokenizer leads back to any target recording, and a neural conditioner with a frozen diffusion model to images">

<sub>Sensor-aware tokenizers → shared multimodal self-attention → one space with images → source-mixing detokenizer to any sensor, neural conditioner + diffusion model to images</sub>

## Release status

| Component | Status |
|:--|:--|
| Inference package, command line, [examples](examples/), tests | ✅ Available |
| Offline replay and local demo | ✅ Available |
| Model weights | ✅ [Hugging Face](https://huggingface.co/NeuroPlato/neuroplato-base) ([model zoo](#model-zoo)) |
| Mouse decoders fine-tuned on MTSD, Sensorium 2022, Du et al. 2025, Allen Visual Coding and Sensorium 2023 | ✅ [Hugging Face](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned) ([model card](docs/MODEL_CARD_MOUSE.md)) |
| Hosted demo | ✅ [Hugging Face](https://huggingface.co/spaces/NeuroPlato/NeuroPlato) |
| Training code | 🗓️ After paper acceptance |

<sub>Image and video reconstruction are described in the paper and are not part of this package yet.</sub>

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
  author  = {Li, Dongyang and Ye, Fan and Zhangren, Zimo and Zhou, Ying and Wang, Liyuan and Jia, Xiaoxuan},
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
