---
license: apache-2.0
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

# NeuroPlato v2 · spike and spike + calcium

This card documents the two v2 models of the [inference package](https://github.com/NeuroPlato/NeuroPlato), the models of version 2 of [arXiv:2612.24909](https://arxiv.org/abs/2612.24909). Both load with the same call as the base model:

```python
import neuroplato as npl

model = npl.NeuroPlato.from_pretrained("NeuroPlato/neuroplato-v2-spike")            # or ...-v2-spike-calcium
```

| Model | Weights | Reads | Parameters |
|:--|:--|:--|--:|
| v2 · spike | [`NeuroPlato/neuroplato-v2-spike`](https://huggingface.co/NeuroPlato/neuroplato-v2-spike) | human EEG, MEG, fMRI; macaque multi-unit activity and LFP; mouse Neuropixels spikes (MTSD) | 219,336,156 |
| v2 · spike + calcium | [`NeuroPlato/neuroplato-v2-spike-calcium`](https://huggingface.co/NeuroPlato/neuroplato-v2-spike-calcium) | the same, plus mouse two-photon calcium imaging | 249,750,116 |

## Model description

As the base model, NeuroPlato v2 maps visual stimuli and neural responses into one 1,024-dimensional space and supports retrieval (decoding), encoding and conversion between recordings. The differences to the base model:

- **Shared Transformer.** 12 blocks of width 384 (base: 8 of width 256), 64 latent sources for time series, feed-forward weights per signal type.
- **Cross-view fusion.** The embedding of a recording is the latency read-out of the base model plus an attention probe over the final token grid of the shared Transformer, after two fusion layers (`neuroplato.fusion`). Several recordings of the same images (up to four) can be fused into one embedding with `model.embed_views`.
- **fMRI entry.** Queries at 256 cortical patch centres attend to the voxels around them (each voxel is a key of its eight nearest centres) instead of the nearest-centre sum of the base model.
- **Neurons and units.** Sensor descriptions may include a functional fingerprint `fp` (66 numbers per neuron or unit), used for the mouse recordings.
- **Calcium entry** (spike + calcium only). Neurons are grouped by cortical position into up to 128 patches; each neuron enters with a weight computed from its description and its position in the patch. Neurons of the training recordings also have learnt per-neuron rows, distributed per recording in `unit_tables/`.

Parameters by part (v2 · spike / v2 · spike + calcium): tokenizer and shared Transformer 159,575,940 / 189,915,532; read-out 12,596,440; cross-view fusion 6,903,424; image tower 15,050,752 / 15,058,944; generation head 9,480,960 / 9,547,136; shared fMRI projection 15,728,640. The frozen image encoder, the participant-specific fMRI projections and the per-neuron calcium tables are excluded.

### The two models are not a calcium ablation

The two checkpoints come from two training runs of the same recipe (10,000 steps, seed 0). Besides the calcium data, they differ in the number of data-parallel ranks: 2 for v2 · spike, 4 for v2 · spike + calcium, which changes the global batch and the number of samples seen in the 10,000 steps. Differences between the two models therefore cannot be attributed to the calcium data alone.

## Files

| Relative path | Role |
|:--|:--|
| `config.json` and `model.safetensors` | Architecture (`"architecture": "xm"`) and stored tensors (1,079 / 1,218 including buffers; 877.5 MB / 999.1 MB) |

Source cards, participant-specific fMRI projections, per-neuron calcium tables and reference outputs for numerical checks will be added to the weights repositories in the layout of the base model (`sources/`, `subject_paths/`, `unit_tables/`, `reference/`).

## Intended use and limits

The intended use, the limits on new individuals, response scale and distribution shift of the [base model card](MODEL_CARD.md) apply. In addition:

- **New mouse recordings.** The fingerprint `fp` of a neuron is computed from image-response pairs of the recording on a fixed image basis that is not part of this package yet. A new calcium recording has no per-neuron table; the model then uses the weights computed from the neuron descriptions only, as it was trained to do for neurons it had not seen.
- **Calcium batches.** Whether calcium input is one value per neuron and where its response window lies is read from all trials passed together. Pass trials of one recording set-up with the same response window in one call (see [DATA.md](DATA.md)).
- **Fusion.** `embed_views` fuses recordings of the same images in the given row order; it does not align trials itself.

## Evaluation

Retrieval with the arXiv v2 protocol, seed 0 (the released checkpoints).

| Model | 14 datasets seen in training | 7 held-out datasets | MEG |
|:--|--:|--:|--:|
| v2 · spike | 63.1 | 12.4 | 83.9 |
| v2 · spike + calcium | 63.1 | 11.0 | 79.4 |

The released code reproduces the research implementation's embeddings on test presentations of every signal type; the reference files in the weights repositories hold those checks.

## License and credit

[Apache 2.0](https://github.com/NeuroPlato/NeuroPlato/blob/main/LICENSE) applies to the inference code and to the weights of both v2 models. The training datasets keep their own terms; see the [base model card](MODEL_CARD.md) and arXiv v2 for the list.
