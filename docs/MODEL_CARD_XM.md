---
license: other
license_name: mitnc-1.0
license_link: LICENSE
tags:
  - neuroscience
  - eeg
  - meg
  - fmri
  - electrophysiology
  - calcium-imaging
  - neuropixels
  - brain-decoding
  - brain-encoding
---

# NeuroPlato-XM

NeuroPlato-XM is the cross-view variant of NeuroPlato ([arXiv:2612.24909](https://arxiv.org/abs/2612.24909)): one model for human EEG, MEG and fMRI, macaque multi-unit activity and LFP, and mouse Neuropixels spikes and two-photon calcium imaging, which can also combine several recordings of the same images into one embedding. It loads with the [inference package](https://github.com/NeuroPlato/NeuroPlato) like the base model:

```python
import neuroplato as npl

model = npl.NeuroPlato.from_pretrained("NeuroPlato/neuroplato-base", revision="v1-xm")
z = model.embed_brain(signal, source)                          # one recording
z = model.embed_views([eeg, meg], [eeg_source, meg_source])    # several recordings of the same images, fused
```

| Weights | Reads | Parameters |
|:--|:--|--:|
| [`NeuroPlato/neuroplato-base`, tag `v1-xm`](https://huggingface.co/NeuroPlato/neuroplato-base/tree/v1-xm) | human EEG, MEG, fMRI; macaque multi-unit activity and LFP; mouse Neuropixels spikes and two-photon calcium imaging | 249,750,116 |

## Relation to the paper

arXiv v1 (Section 2.6, Fig. 6f and Supplementary Fig. 10) describes NeuroPlato-XM, a variant trained on paired recordings with NOD and MTSD added, and reports its results averaged over two seeds of an earlier training run. **This checkpoint is a later training run of the same design and is not the run behind those numbers.** It also differs in two ways: its training data add mouse two-photon calcium imaging (Sensorium 2022 and Du et al. 2025), and its shared Transformer is 12 blocks of width 384. Its results will be reported with the next version of the paper; until then, treat the numbers of arXiv v1 as describing the design, not this file.

## Model description

As the base model of the first release (NeuroPlato v1), NeuroPlato-XM maps visual stimuli and neural responses into one 1,024-dimensional space and supports retrieval (decoding), encoding and conversion between recordings. The differences to the base model:

- **Shared Transformer.** 12 blocks of width 384 (base: 8 of width 256), 64 latent sources for time series, feed-forward weights per signal type.
- **Cross-view fusion.** The embedding of a recording is the latency read-out of the base model plus an attention probe (four queries) over the final token grid of the shared Transformer, after two cross-view attention layers with eight heads (`neuroplato.fusion`). Up to four recordings of the same images can be fused into one embedding with `model.embed_views`.
- **fMRI entry.** Queries at 256 cortical patch centres attend to the voxels around them (each voxel is a key of its eight nearest centres) instead of the nearest-centre sum of the base model.
- **Neurons and units.** Sensor descriptions may include a functional fingerprint `fp` (66 numbers per neuron or unit), used for the mouse recordings.
- **Calcium entry.** Neurons are grouped by cortical position into up to 128 patches; each neuron enters with a weight computed from its description and its position in the patch (signal type `calcium`, see [DATA.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md)).

Parameters by part: tokenizer and shared Transformer 189,915,532; read-out 12,596,440; cross-view fusion 6,903,424; image tower 15,058,944; generation head 9,547,136; shared fMRI projection 15,728,640. The frozen image encoder, the participant-specific fMRI projections and the per-neuron calcium rows of the training recordings are excluded; the latent-prediction head used only in training is not part of the release.

## Training

- **Data.** The human and macaque datasets of the main pretraining corpus (arXiv v1), NOD (EEG, MEG and fMRI), MTSD Neuropixels spikes, and two-photon calcium imaging from Sensorium 2022 and Du et al. 2025. One mouse of each calcium dataset and all recordings of one MTSD mouse were held out.
- **Run.** 10,000 steps, seed 0, four data-parallel ranks (research run `XM7LC_fxat_s0`).

## Files

| Relative path | Role |
|:--|:--|
| `config.json` | Architecture (`"architecture": "xm"`) and sizes |
| `model.safetensors` | 1,218 stored tensors including buffers, 999.1 MB |

sha256: `model.safetensors` c99e8476e3f9e783b17bfe0a1056685db47bf5d95fa9d146c5bbd294bb98f989, `config.json` 10d32e35afef644fbb70adfe17af00f751465af8b19371055c801149b6428603.

This tag holds the weights only. Source cards (`model.source(name)`), participant-specific fMRI projections and the per-neuron calcium rows of the training recordings are not included yet: describe a recording with your own `Source` (see [DATA.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md)). A calcium recording without per-neuron rows uses the weights computed from the neuron descriptions, as the model was trained to do for neurons it had not seen.

## Numerical check

On test presentations of 30 recordings covering every signal type (EEG, MEG, fMRI, macaque multi-unit activity and LFP, mouse spikes and calcium imaging), the released code reproduces the embeddings of the research implementation within 3.8 × 10⁻⁵ (relative 2.5 × 10⁻⁷; float32 on GPU, TF32 off), with identical image embeddings, encoding and conversion outputs, and the same top-1 retrieval for all 30 recordings.

## Intended use and limits

The intended use, the limits on new individuals, response scale and distribution shift of the [base model card](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/MODEL_CARD_V1.md) apply. In addition:

- **New mouse recordings.** The fingerprint `fp` of a neuron is computed from image-response pairs of the recording on a fixed image basis that is not part of this package yet; leave it out for new recordings.
- **Calcium batches.** Whether calcium input is one value per neuron and where its response window lies is read from all trials passed together. Pass trials of one recording set-up with the same response window in one call.
- **Fusion.** `embed_views` fuses recordings of the same images in the given row order; it does not align trials itself.

## License and credit

The inference code is released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/NeuroPlato/NeuroPlato/blob/main/LICENSE); these weights are released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://huggingface.co/NeuroPlato/neuroplato-base/blob/v1-xm/LICENSE). The training datasets keep their own terms; see the [base model card](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/MODEL_CARD_V1.md) and the paper for the list. Please cite [arXiv:2612.24909](https://arxiv.org/abs/2612.24909).
