<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="assets/neuroplato-wordmark.svg" width="455">
  </picture>

  <h3>A foundation model of visual brain activity across modalities and species</h3>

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

| Component | Status |
|:--|:--|
| Inference package, command line, [examples](examples/), tests | In this repository |
| Offline replay and local demo | In this repository |
| Model weights | Not released yet |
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

With the validation bundle this prints `6 of 24 correct`. More: [decode](examples/01_decode.py), [encode](examples/02_encode.py), [convert](examples/03_convert.py), [your own images](examples/04_your_own_images.py) (needs `".[vision]"` and the frozen [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder), about 2.5 GB).

## Demo

```bash
neuroplato demo
```

Runs on your machine with a model bundle. EEG and MEG maps are [dSPM source estimates](docs/DATA.md#eeg-and-meg-source-estimates) on a template cortex, with limited spatial resolution.

| Decode · EEG to image | Convert · human MEG to macaque MUA |
|:--:|:--:|
| [![Decode tab with a ranked image gallery and an EEG source estimate on both hemispheres](assets/demo_decode.jpg)](assets/demo_decode.jpg) | [![Convert tab comparing predicted and measured macaque activity](assets/demo_convert.jpg)](assets/demo_convert.jpg) |

## Model

The base inference model has 91.7M parameters (366.9 MB). This excludes the frozen image encoder and the individual fMRI projections. Details are in the [model card](docs/MODEL_CARD.md).

<details>
<summary><strong>How the architecture connects the three tasks</strong></summary>

<img src="assets/fig/architecture.png" alt="Model architecture with sensor and temporal tokenization, attention, shared representations and read-outs" width="100%">

The neural tokenizer combines sensor geometry with a trial’s signal. A shared network maps each recording to a vector in the same space as the image tower. For retrieval, we average normalized trial vectors and rank the gallery by cosine similarity. For encoding and conversion, the generation head maps an image or brain embedding to a signal at each target sensor.

</details>

## Results

Top-1 image retrieval on held-out test images, from the paper. Repeated presentations are averaged, and results average two training runs.

| Benchmark | Individuals | Candidates | Chance | Top-1 |
|:--|--:|--:|--:|--:|
| THINGS-EEG2 | 10 | 200 | 0.5% | **96.3%** |
| THINGS-MEG | 4 | 200 | 0.5% | **81.2%** |
| THINGS-fMRI | 3 | 100 | 1.0% | **90.8%** |
| TVSD MUA | 2 | 100 | 1.0% | **99.5%** |
| TVSD LFP | 2 | 100 | 1.0% | **99.8%** |

For participants absent from training, THINGS-EEG2 retrieval is **25.9%**.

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

The arXiv number will be added when the paper is announced.

## License and acknowledgements

Code: [Apache 2.0](LICENSE). Data, pictures and third-party components keep their [own terms](docs/DATA.md#sources-and-terms).

We thank the participants and teams behind THINGS, THINGSplus, THINGS-EEG2, THINGS-data, TVSD and the other datasets listed in the data guide, and the developers of OpenCLIP, IP-Adapter, PyTorch, Hugging Face and Gradio.
