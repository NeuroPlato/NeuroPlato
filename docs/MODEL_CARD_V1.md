# NeuroPlato v1

This card documents the first release (v1) of the [inference package](https://github.com/NeuroPlato/NeuroPlato), as used for the results of [arXiv:2612.24909](https://arxiv.org/abs/2612.24909) (version 1). The weights are on Hugging Face as revision [`v1`](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1); the current models are described in [MODEL_CARD.md](MODEL_CARD.md).

## Model description

NeuroPlato represents visual stimuli and neural responses in a common 1,024-dimensional space. The base model supports human EEG, MEG and fMRI and macaque multi-unit activity and local field potentials.

| Task | Given | Returned |
|:--|:--|:--|
| Retrieval | Single or repeated visual responses and a fixed image gallery | Candidate indices and cosine similarities |
| Encoding | An image embedding and a target source card | Predicted activity at each sensor or voxel |
| Conversion | Brain responses and source and target cards | Predicted responses in the target recording system |

The model uses 64 latent sources for temporal signals, 256 spatial patches for fMRI and eight Transformer blocks. The 91,698,776 parameters include 48,296,576 in the neural tokenizer and Transformer, 8,401,112 in the read-out, 15,034,368 in the image tower, 9,480,960 in the generation head and 10,485,760 in the shared fMRI projection. The frozen image encoder and participant-specific fMRI projections are excluded.

## Files

Revision [`v1`](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1) of the weights repository uses this layout. No model files or trial arrays are included in Git.

| Relative path | Role |
|:--|:--|
| `config.json` and `model.safetensors` | Architecture and 783 stored tensors, including buffers. The weight file is 366.9 MB. |
| `sources/index.json` and `sources/<dataset>/<individual>.npz` | 21 recording descriptions for 17 human participants and two macaques, each macaque recorded with MUA and LFP |
| `examples/index.json` and `examples/<dataset>/<individual>.npz` | Nine extracts with trial responses, image labels, cached gallery embeddings and measured means |
| `examples/pictures/` | 372 THINGSplus concept illustrations for the live demo |
| `reference/index.json` and `reference/<dataset>/<individual>.npz` | Nine sets of reference inputs and research outputs for numerical checks |

## Usage

Install the code as described in the [quickstart](https://github.com/NeuroPlato/NeuroPlato#quickstart). `from_pretrained()` downloads the weights repository into the Hugging Face cache on first use. The code of tag `v1` needs a local copy: `hf download NeuroPlato/neuroplato-base --revision v1 --local-dir weights`.

```python
import neuroplato as npl
from neuroplato.data import load_example

model = npl.NeuroPlato.from_pretrained(revision="v1")
ex = load_example("things-eeg2/sub-01", revision="v1")
use = ex.trial_rep == 0
z = model.embed_brain(ex.trials[use], ex.source)
indices, scores = npl.retrieve(z, ex.gallery_z, k=5)
print(indices.shape, scores.shape)
```

Both outputs have shape `(24, 5)`. Each row ranks candidates for one presentation. To embed new images, install the vision extra and load the separately distributed [OpenCLIP ViT-H/14 image encoder](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder). Cached galleries do not require that download.

## Intended use and limits

This model supports research on visual responses to controlled stimuli. Use recordings with appropriate consent and permissions. It has no clinical, diagnostic or individual decision-making validation. The retrieval task assumes a known gallery and time-locked recordings. It cannot infer private thoughts or reconstruct arbitrary experiences.

- **New individuals.** Recording geometry and preprocessing matter. An unseen participant needs a compatible card. An absent participant-specific fMRI projection changes the inference path for affected datasets.
- **Response scale.** Predictions are in model-normalized units. Evaluate correlation across shared images. A pattern correlation within one image has a different interpretation.
- **Distribution shift.** The validation sets cover a limited range of visual stimuli, tasks and recording hardware. Performance outside these conditions is unknown.
- **Scope.** Image reconstruction, mouse recordings and training are outside this release.

## Training data and provenance

The study’s base-model dataset table lists 98 training individuals and 15 additional held-out individuals across 12 datasets. MEG and fMRI in THINGS-data count separately. The local examples come from THINGS-EEG2, THINGS-data and TVSD. The remaining datasets are listed to document training provenance.

| Dataset | Recording | Source terms and access |
|:--|:--|:--|
| [THINGS-EEG2](https://osf.io/3jk45/) | EEG | CC BY 4.0 for the recordings. Original stimulus images are excluded. [Gifford et al., 2022](https://doi.org/10.1016/j.neuroimage.2022.119754) |
| [THINGS-data](https://doi.org/10.25452/figshare.plus.c.6161151) | MEG and fMRI | CC0 1.0 for the corresponding recordings. [Hebart et al., 2023](https://doi.org/10.7554/eLife.82580) |
| [TVSD](https://doi.gin.g-node.org/10.12751/g-node.hc7zlv/) | Macaque MUA and LFP | CC BY 4.0. Papale and Roelfsema, *THINGS Ventral-stream Spiking Dataset*, 2024 |
| [Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M) | EEG | CC BY-NC-SA 4.0 on the dataset card |
| [THINGS-EEG1](https://openneuro.org/datasets/ds003825) | EEG | CC0 on OpenNeuro. Check the specific distribution when using a mirror. |
| [Active Visual Semantics](https://www.kietzmannlab.uni-osnabrueck.de/avs/data_access.html) | MEG | CC BY 4.0, with additional attribution and ethical-use guidance. Scene images have separate terms. |
| [Natural Scenes Dataset](https://naturalscenesdataset.org/) | fMRI | NSD Data Sharing and Usage Agreement. Participants’ files and dataset components are excluded. |
| [CNeuroMod-THINGS](https://docs.cneuromod.ca/contents/license.html) | fMRI | CC0 for openly released participants. Access to sub-04 requires a separate agreement. |
| [LAION-fMRI](https://laion-fmri.hebartlab.com/faq.html) | fMRI | CC0 for fMRI and derivatives. Stimuli are subject to a separate data use agreement and are excluded. |
| [BOLD5000](https://bold5000-dataset.github.io/website/terms.html) | fMRI | CC0 for fMRI. Images and original annotations have separate terms. |
| [Caption Scene Dataset](https://github.com/lishurui0612/caption_scene_dataset) | fMRI | Access the data through the linked Science Data Bank record. The companion repository uses CC BY-NC-ND 4.0. Confirm the terms of the data files separately. |

The experimental photographs are excluded. Display images come from the [THINGSplus CC0 set](https://things-initiative.org/) (Stoinski, Perkuhn and Hebart, 2024). [Data preparation, source terms and attribution](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md) are maintained with the code.

## Evaluation

Image retrieval on held-out images for participants included in training. The study averaged two runs and pooled repeated presentations. These results are for the base study protocol in Fig. 2b. The released checkpoint is one of the two runs, so scores measured with it alone can differ slightly.

| Benchmark | Candidates | Chance | Top-1 |
|:--|--:|--:|--:|
| THINGS-EEG2 | 200 | 0.5% | 96.3% |
| THINGS-MEG | 200 | 0.5% | 81.2% |
| THINGS-fMRI | 100 | 1% | 90.8% |
| TVSD MUA | 100 | 1% | 99.5% |
| TVSD LFP | 100 | 1% | 99.8% |

With individuals held out, THINGS-EEG2 top-1 accuracy was 25.9%. The reference fixtures test agreement with the research implementation. They do not estimate population performance.

## License and credit

The original inference code is released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/NeuroPlato/NeuroPlato/blob/main/LICENSE). The weights of v1, trained on all datasets listed above, are released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://huggingface.co/NeuroPlato/neuroplato-base/blob/v1/LICENSE). The recording extracts in the weights repository keep the terms of their datasets (THINGS-EEG2 and TVSD: CC BY 4.0; THINGS-data: CC0 1.0), and the training datasets keep their own terms, listed above.

### Authors and affiliations

**Dongyang Li**<sup>1,3,4</sup> · **Fan Ye**<sup>1,3,4</sup> · **Liyuan Wang**<sup>2,3,&#42;</sup> · **Xiaoxuan Jia**<sup>1,3,4,&#42;</sup>

1. Center for Life Sciences and Artificial Intelligence, School of Life Sciences, Tsinghua University, Beijing, China
2. Department of Psychological and Cognitive Sciences, Tsinghua University, Beijing, China
3. IDG/McGovern Institute for Brain Research, Tsinghua University, Beijing, China
4. Tsinghua-Peking Center for Life Sciences, Tsinghua University, Beijing, China

<sup>&#42;</sup> Corresponding authors are **Liyuan Wang** and **Xiaoxuan Jia**.

Please cite the paper: Li, D., Ye, F., Wang, L. & Jia, X. *A foundation model of visual brain activity across modalities and species*. arXiv:2612.24909 (2026). https://arxiv.org/abs/2612.24909
