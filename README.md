<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/neuroplato-wordmark-dark.svg">
    <img alt="NeuroPlato" src="assets/neuroplato-wordmark.svg" width="455">
  </picture>

  <h3>One model for visual brain responses across people, macaques and recording techniques</h3>

  <a href="#try-the-replay">Offline replay</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-demo">Live demo</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a> ·
  <a href="docs/DATA.md">Data</a>
</div>

<a href="assets/neuroplato_still.png"><img src="assets/neuroplato.webp" width="100%" alt="EEG source estimates accompany the retrieval of a crab from 200 images. An image and a human MEG recording independently predict macaque activity. The MEG source estimates step through time."></a>

*Left to right · As more EEG presentations are averaged, the crab rises to first place. An image and a human MEG recording independently predict activity across 1,024 macaque electrodes.* [View the final frame](assets/neuroplato_still.png)

NeuroPlato maps visual stimuli and brain recordings into a shared space. A single neural tokenizer reads human **EEG, MEG and fMRI** and macaque **multi-unit activity (MUA) and local field potentials (LFP)**. A shared Transformer and task heads use that space for image retrieval, response prediction and conversion between recordings.

## Try the replay

**Can a second look change the model’s mind?** Open [demo/replay.html](demo/replay.html) in a browser **from your local checkout**. Keep the adjacent files in place. No installation, account or weights are needed.

Select **Crab**. With one presentation the image ranks 26th out of 200. Move the slider to 80 and it ranks first. Try **Bun** next. Even after 80 presentations it ranks second. The blue curve tracks all 24 queries, including the misses.

| EEG presentations averaged per query | 1 | 4 | 8 | 80 |
|:--|--:|--:|--:|--:|
| Correct first choices | 6 / 24 | 16 / 24 | 23 / 24 | 23 / 24 |
| Top-1 accuracy | 25.0% | 66.7% | 95.8% | 95.8% |

This replay uses saved model rankings from one THINGS-EEG2 participant. The pictures are [THINGSplus](https://things-initiative.org/) illustrations of the same concepts. The gallery embeddings were computed from the original experimental photographs, which are excluded from this repository.

## Release status

| Component | Availability |
|:--|:--|
| Inference package, CLI, tests and [four Python examples](examples/) | In this private preview |
| Offline EEG replay | Runs directly from the checkout |
| Three-tab Gradio demo | Runs locally with a compatible model and example bundle |
| Model weights and recordings | Separate from Git. Checkpoint selection awaits the multimodal latent prediction experiments. |
| Training code | Planned after paper acceptance |

The current package implements retrieval, encoding and conversion for five signal types. Image reconstruction and mouse models are outside this preview. There is no hosted inference service.

## Quickstart

Use Python 3.10 or later in a fresh virtual environment. From the repository root, install the package and demo dependencies together.

```bash
python -m pip install ".[demo]"
```

**For live inference**, place a compatible bundle in `weights/` or set `NEUROPLATO_REPO` to its directory. The [model card](docs/MODEL_CARD.md#files) shows the layout. A private Hub repository ID is also supported when available to your account. No checkpoint is bundled or downloaded by default. Without a bundle, use the [offline replay](#try-the-replay).

```bash
neuroplato info
neuroplato examples
neuroplato decode things-eeg2/sub-01 --repetitions 1 --show 1
```

The last command uses only 24 EEG trials. With the validation bundle it gives **25.0% top-1** and **58.3% top-5** against 200 candidates. Omit `--repetitions` to use every presentation. The full EEG example has 1,920 trials and can take over a minute on CPU.

### The same retrieval in Python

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

Expected output with the validation bundle is `6 of 24 correct`. Ranks are zero-based. For recordings with missing sensors, pass the matching slice of `ex.mask` as `valid`. [Full example](examples/01_decode.py)

## Live demo

```bash
neuroplato demo
```

The Gradio app runs on the loopback interface. Select a recording and a picture in **Decode**. The selected query runs first, then the app computes the full accuracy curve. **Encode** compares predicted and measured responses. **Convert** lets you change both the source and target, including across species.

| Decode · EEG to image | Convert · human MEG to macaque MUA |
|:--:|:--:|
| [![Decode tab with a ranked image gallery and an EEG source estimate on both hemispheres](assets/demo_decode.jpg)](assets/demo_decode.jpg) | [![Convert tab comparing predicted and measured macaque activity](assets/demo_convert.jpg)](assets/demo_convert.jpg) |

For EEG and MEG, drag the [dSPM source estimates](docs/DATA.md#eeg-and-meg-source-estimates) to rotate them, scroll or pinch to zoom and use **Play** to explore 20 ms bins. **Full response** retains the shared evoked activity. Switch to **Image contrast** to remove it. Select a vertex to compare prediction and measurement. **Difference** shows measured minus predicted, with white at zero. Sensor and source correlations always use image contrasts. Template estimates have limited spatial resolution.

## Predict responses

| Task | Input | Output with the validation bundle |
|:--|:--|:--|
| [Encode](examples/02_encode.py) | 200 precomputed image embeddings | MEG, 200 images × 271 sensors × 200 samples, mean *r* = 0.141 |
| [Convert](examples/03_convert.py) | 288 human MEG trials, pooled by image | Macaque MUA, 24 images × 1,024 electrodes × 200 samples, mean *r* = 0.219 |

```bash
neuroplato encode things-meg/sub-01
neuroplato convert things-meg/sub-01 tvsd-mua/monkey-F
```

Conversion uses the source recording and the target sensor description. It can be scored only where the recordings share test images. The examples above report Pearson correlation across images, averaged over sensors and time bins. The [data guide](docs/DATA.md) explains the input units, masks and scoring bins.

### Bring your own images

The examples above use cached image embeddings. For [new pictures](examples/04_your_own_images.py), install the vision extra. The first run also needs the frozen [ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder) (about 2.5 GB).

```bash
python -m pip install ".[vision]"
python examples/04_your_own_images.py examples/images/cat.jpg examples/images/hovercraft.jpg
```

The example returns two 1,024-dimensional embeddings and a predicted MEG response of shape `(2, 271, 200)`. The two pictures are from the THINGSplus CC0 set.

## Model and weights

| Model | Parameters | Weight file | Supported signals | Access |
|:--|--:|--:|:--|:--|
| Base inference model used for validation | 91.7M | 366.9 MB | EEG, MEG, fMRI, MUA, LFP | Local validation only |
| Multimodal latent prediction model | Pending selection | — | To be evaluated | Planned for the NeuroPlato organization on Hugging Face |

The base count includes the neural tokenizer and Transformer, read-out, image tower, generation head and shared fMRI projection. It excludes the frozen visual encoder and individual fMRI projections. The current examples and numbers refer to the base model.

<details>
<summary><strong>How the architecture connects the three tasks</strong></summary>

<img src="assets/fig/architecture.png" alt="Model architecture with sensor and temporal tokenization, attention, shared representations and read-outs" width="100%">

The neural tokenizer combines sensor geometry with a trial’s signal. A shared network maps each recording to a vector in the same space as the image tower. For retrieval, we average normalized trial vectors and rank the gallery by cosine similarity. For encoding and conversion, the generation head maps an image or brain embedding to a signal at each target sensor.

[Research overview](assets/fig/overview_data_tasks.png) · [Selected decoding examples from the study](assets/fig/decoding_examples.png). The study includes tasks beyond the inference package.

</details>

## Results

**Study benchmark · Image retrieval**. The table follows Fig. 2b and the supplementary individual-level results. Test images are held out. The individuals here contributed training recordings. Results average two training runs and use repeated presentations. Gallery size determines chance accuracy.

| Benchmark | Individuals | Candidates | Chance | Top-1 |
|:--|--:|--:|--:|--:|
| THINGS-EEG2 | 10 | 200 | 0.5% | **96.3%** |
| THINGS-MEG | 4 | 200 | 0.5% | **81.2%** |
| THINGS-fMRI | 3 | 100 | 1.0% | **90.8%** |
| TVSD MUA | 2 | 100 | 1.0% | **99.5%** |
| TVSD LFP | 2 | 100 | 1.0% | **99.8%** |

The two TVSD rows describe the same macaques. Generalization to a new individual is harder. For example, THINGS-EEG2 retrieval drops to **25.9%** in the study’s held-out-individual evaluation. The replay uses one checkpoint and a subset of one participant’s test images. It cannot reproduce the study averages.

## Verification and troubleshooting

```bash
python -m pip install ".[dev]"
python -m pytest -q
```

The unit tests work without weights. With a complete validation bundle, the reference tests also compare neural embeddings, image embeddings and generated responses with saved research outputs for all five signal types. The preview was tested on CPU with Python 3.12 and PyTorch 2.15.

| Symptom | What to check |
|:--|:--|
| `No model bundle configured` | Check that `weights/config.json` exists or provide an explicit bundle with `neuroplato --repo … info`. |
| An example file is missing | Check the [example index](docs/DATA.md#example-recordings) and make sure the model and data versions match. |
| Conversion reports no shared test images | Try THINGS-MEG and TVSD. THINGS-EEG2 uses a different test set. |
| The first demo curve takes time | Each presentation is embedded once. The app caches its results for the session. |

## Authors and citation

**Dongyang Li**<sup>1,3,4</sup> · **Fan Ye**<sup>1,3,4</sup> · **Liyuan Wang**<sup>2,3,&#42;</sup> · **Xiaoxuan Jia**<sup>1,3,4,&#42;</sup>

1. Center for Life Sciences and Artificial Intelligence, School of Life Sciences, Tsinghua University, Beijing, China
2. Department of Psychological and Cognitive Sciences, Tsinghua University, Beijing, China
3. IDG/McGovern Institute for Brain Research, Tsinghua University, Beijing, China
4. Tsinghua-Peking Center for Life Sciences, Tsinghua University, Beijing, China

<sup>&#42;</sup> Corresponding authors are **Liyuan Wang** and **Xiaoxuan Jia**.

The manuscript is in preparation. Until the paper citation is available, cite the software as *NeuroPlato, inference preview v0.1.0* and include the commit identifier. For software questions, use the private repository’s [issue tracker](https://github.com/NeuroPlato/NeuroPlato/issues).

## License and acknowledgements

The original inference code is licensed under [Apache 2.0](LICENSE). The [model card](docs/MODEL_CARD.md) explains the planned weights policy. Data, illustrations and third-party components retain their [source terms and credits](docs/DATA.md#sources-and-terms).

We thank the participants and teams behind THINGS, THINGSplus, THINGS-EEG2, THINGS-data, TVSD and the other datasets listed in the data guide, and the developers of OpenCLIP, IP-Adapter, PyTorch, Hugging Face and Gradio.
