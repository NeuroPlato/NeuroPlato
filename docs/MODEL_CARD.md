# NeuroPlato model card

NeuroPlato is a foundation model of visual brain activity ([arXiv:2612.24909](https://arxiv.org/abs/2612.24909)). One model maps images and recordings of seven modalities in three species into a common 1,024-dimensional space: human EEG, MEG and fMRI, macaque multi-unit activity and LFP, and mouse spikes and two-photon calcium imaging. The models come in four sizes, together with recording descriptions and example recordings. They load with the [inference package](https://github.com/NeuroPlato/NeuroPlato):

```python
import neuroplato as npl

model = npl.NeuroPlato.from_pretrained()                       # L, the main model
model = npl.NeuroPlato.from_pretrained(size="S")               # or "M", "XL"
z = model.embed_brain(signal, source)                          # one recording
z = model.embed_views([eeg, meg], [eeg_source, meg_source])    # several recordings of the same images, fused
```

| Size | Folder | Width × blocks | Neural encoder | Released parameters |
|:--|:--|:--|--:|--:|
| XL | `XL/` | 512 × 16 | 515.0M | 587,053,796 |
| **L** (default) | root | 384 × 12 | 220.1M | 278,775,012 |
| M | `M/` | 256 × 8 | 67.7M | 113,910,756 |
| S | `S/` | 128 × 6 | 14.5M | 49,361,124 |

*Neural encoder* counts the neural tokenizers and transformer, without individual-specific fMRI maps and per-neuron calcium embeddings. *Released parameters* counts all weights in `model.safetensors`:

| Released parameters | XL | L | M | S |
|:--|--:|--:|--:|--:|
| Neural tokenizers and transformer | 513,120,908 | 218,808,588 | 66,862,988 | 14,052,364 |
| Read-out to the common space | 16,791,768 | 12,596,440 | 8,401,112 | 4,205,784 |
| Image projection head | 15,058,944 | 15,058,944 | 15,058,944 | 15,058,944 |
| Detokenizer | 9,547,136 | 9,678,976 | 9,678,976 | 9,678,976 |
| Shared fMRI projection | 20,971,520 | 15,728,640 | 10,485,760 | 5,242,880 |
| Cross-view fusion head | 11,563,520 | 6,903,424 | 3,422,976 | 1,122,176 |
| **Total** | 587,053,796 | 278,775,012 | 113,910,756 | 49,361,124 |

The *Neural encoder* count also includes parameters that no computation of the final model uses: 1,902,080 (XL), 1,329,664 (L), 855,552 (M) and 479,744 (S). They are left out of the files. Added to the first row, they give 515,022,988, 220,138,252, 67,718,540 and 14,532,108. `model.safetensors` contains no individual-specific fMRI maps, no per-neuron calcium embeddings and no weights of the frozen image encoder.

## Tasks

| Task | Given | Returned |
|:--|:--|:--|
| Decoding | Single or repeated responses and an image gallery | Candidate indices and cosine similarities |
| Encoding | An image embedding and a description of the target sensors | Predicted response at each sensor, voxel, neuron or unit (mouse spikes: L, M and S) |
| Conversion | A recording and the descriptions of its sensors and of the target sensors | Predicted response in the target recording (mouse spikes: L, M and S) |
| Fusion | Up to four recordings of the same images | One embedding per image |

## Model description

- **Tokenizers.** EEG, MEG, multi-unit activity, LFP and mouse spikes are divided into ten temporal patches; in each patch, 64 learned queries per modality pool the responses across sites by attention. For fMRI, local cross-attention pools voxels around 256 cortical centres. For calcium imaging, weighted responses are summed within up to 128 spatial patches. Each modality has its own input projection, queries, feed-forward layers and read-out.
- **Transformer.** Blocks of self-attention over time and over space, shared across modalities.
- **Image side.** A projection head pools patch tokens of layers 8, 11, 16 and 24 of a frozen OpenCLIP ViT-H/14.
- **Detokenizer.** It generates 128 latent sources per temporal patch and mixes them at every target site with weights predicted from the sensor descriptors.
- **Mouse spike output.** After joint pretraining, the spike output layer and its modality embedding (131,840 parameters) were trained on MTSD with all other weights frozen, separately for L, M and S. XL has no spike output layer.

## Training

Joint pretraining on 16 datasets (6.5 million trials, 189,000 images) for 10,000 steps (seed 1 for XL, seed 0 for L, M and S). Excluded from training: the 372 THINGS concepts of the THINGS-EEG2, THINGS-MEG and TVSD test sets and 149 validation concepts, the held-out individuals of the main split (18, among them one mouse each of MTSD, Sensorium 2022 and Du et al. 2025) and four further NSD participants.

| Species | Datasets |
|:--|:--|
| Human | THINGS-EEG1, THINGS-EEG2, Alljoined-1.6M, THINGS-MEG, AVS, THINGS-fMRI, NSD, CNeuroMod-THINGS, LAION-fMRI, BOLD5000, CSD, NOD (EEG, MEG, fMRI) |
| Macaque | TVSD (multi-unit activity and LFP) |
| Mouse | MTSD (Neuropixels spikes), Sensorium 2022 and Du et al. 2025 (calcium imaging) |

## Evaluation

Top-1 image retrieval on held-out images in individuals included in training (size L, mean of two training runs, repetitions averaged; NOD shows each image once).

| Benchmark | Signal | Candidates | Chance | Top-1 |
|:--|:--|--:|--:|--:|
| THINGS-EEG2 | Human EEG | 200 | 0.5% | 97.4% |
| THINGS-EEG1 | Human EEG | 200 | 0.5% | 28.1% |
| Alljoined-1.6M | Human EEG | 200 | 0.5% | 25.5% |
| NOD | Human EEG | 206–412 | ≤&nbsp;0.49% | 5.1% |
| THINGS-MEG | Human MEG | 200 | 0.5% | 81.8% |
| NOD | Human MEG | 103–412 | ≤&nbsp;0.97% | 5.4% |
| AVS | Human MEG | 964–990 | ≤&nbsp;0.10% | 2.7% |
| THINGS-fMRI | Human fMRI | 100 | 1.0% | 94.0% |
| NSD | Human fMRI | 300 | 0.33% | 97.4% |
| LAION-fMRI | Human fMRI | 881 | 0.11% | 93.1% |
| BOLD5000 | Human fMRI | 103 | 0.97% | 43.4% |
| CNeuroMod-THINGS | Human fMRI | 1,554 | 0.06% | 38.5% |
| NOD | Human fMRI | 103–412 | ≤&nbsp;0.97% | 10.5% |
| CSD | Human fMRI | 543–549 | ≤&nbsp;0.18% | 2.7% |
| TVSD | Macaque multi-unit activity | 100 | 1.0% | 100% |
| TVSD | Macaque LFP | 100 | 1.0% | 100% |
| MTSD | Mouse Neuropixels spikes | 100 | 1.0% | 43.3% |
| Sensorium 2022 | Mouse calcium imaging | 100 | 1.0% | 86.9% |
| Du et al. 2025 | Mouse calcium imaging | 500 | 0.2% | 38.5% |

Single EEG trials reach 35.8% on THINGS-EEG2. With individuals held out in fivefold cross-validation, accuracy is 26.2% on THINGS-EEG2, 9.5% on THINGS-MEG, 39.7% on THINGS-fMRI and 35.8% on NSD. Those scores come from the cross-validation models, which are not part of the weights repository.

The released weights on the same test sets, one training run per size (seed 1 for XL, seed 0 for L, M and S):

| Benchmark | Candidates | XL | L | M | S |
|:--|--:|--:|--:|--:|--:|
| THINGS-EEG2 | 200 | 98.2% | 97.0% | 96.6% | 93.2% |
| THINGS-EEG2, single trials | 200 | 36.5% | 35.5% | 34.1% | 29.6% |
| THINGS-MEG | 200 | 81.5% | 81.9% | 78.1% | 72.0% |
| THINGS-fMRI | 100 | 92.3% | 93.3% | 93.7% | 89.7% |
| NSD | 300 | 97.2% | 97.4% | 97.1% | 96.8% |
| LAION-fMRI | 881 | 92.9% | 94.0% | 91.7% | 91.1% |
| TVSD, multi-unit activity | 100 | 100% | 100% | 100% | 100% |
| TVSD, LFP | 100 | 100% | 100% | 99.0% | 100% |
| MTSD | 100 | 43.7% | 42.3% | 41.2% | 35.8% |
| Sensorium 2022 | 100 | 87.5% | 87.0% | 84.5% | 85.3% |
| Du et al. 2025 | 500 | 38.4% | 39.1% | 39.5% | 37.2% |

Human and macaque recordings: trial embeddings averaged across repetitions before ranking. Mouse recordings: responses averaged across repetitions before the model. NSD: neural-to-image accuracy over 30 draws of 300 candidates.

## Files

The [weights repository](https://huggingface.co/NeuroPlato/neuroplato-base) uses this layout.

| Relative path | Role |
|:--|:--|
| `config.json`, `model.safetensors` | Size L |
| `XL/`, `M/`, `S/` | The same two files for sizes XL, M and S, and `galleries.safetensors`, their candidate embeddings of the example recordings |
| `sources/index.json`, `sources/<dataset>/<individual>.npz` | 21 recording descriptions: 17 human participants (THINGS-EEG2, THINGS-MEG, THINGS-fMRI) and two macaques (TVSD, multi-unit activity and LFP each) |
| `examples/index.json`, `examples/<dataset>/<individual>.npz` | Nine extracts with trial responses, image labels, candidate embeddings of size L and measured means |
| `examples/pictures/` | 372 THINGSplus concept illustrations for the demo |
| `reference/index.json`, `reference/<dataset>/<individual>.npz` | Reference inputs and research outputs of size L for five recordings, one per human and macaque signal |
| `SHA256SUMS` | Checksums of all weight files |

The first release (model card [MODEL_CARD_V1.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/MODEL_CARD_V1.md)) stays available as revision `v1` of the same repository: `from_pretrained(revision="v1")` and `load_example(name, revision="v1")`.

## Numerical check

For each size, the `neuroplato` package was compared with the research code on 30 recordings, 10 of them outside the training set, covering EEG, MEG, fMRI, macaque multi-unit activity, LFP, spikes and calcium imaging. Both ran on the same GPU with the same inputs.

| Output | XL | L | M | S |
|:--|--:|--:|--:|--:|
| Brain embeddings, largest relative difference | 3.5e-7 | 3.4e-7 | 2.6e-7 | 2.8e-7 |
| Image embeddings, encoding and conversion, largest relative difference | 0 | 0 | 0 | 0 |
| Recordings with equal top-1 accuracy | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |

For XL, encoding and conversion were compared on the 28 recordings other than spikes.

## Intended use and limits

This model supports research on visual responses to controlled stimuli. Use recordings with appropriate consent and permissions. It has no clinical, diagnostic or individual decision-making validation. Retrieval assumes a known gallery and time-locked recordings.

- **New humans and macaques.** Sensor descriptors are estimated from unlabelled recordings; the weights stay unchanged. A participant outside the training set has no participant-specific fMRI map.
- **New mice.** The tuning fingerprint of a neuron or unit is estimated from image–response pairs of the recording, on an image basis that is not part of this package yet. Leave `fp` out for new recordings.
- **Predicted mouse spikes.** On validation images, the predictions correlate with the recorded responses at a mean Pearson *r* of 0.045 (L), 0.046 (M) and 0.044 (S) per unit across the 126 training recordings. XL decodes mouse spikes but does not predict them: it has no spike output layer.
- **Response scale.** Predictions are in normalised units. Evaluate correlations across images.
- **Calcium batches.** Pass trials of one recording set-up with the same response window in one call: the response window is read from all trials passed together.
- **Scope.** Image and video reconstruction are not part of the weights repository. The decoders fine-tuned on mouse recordings are in [`neuroplato-mouse-finetuned`](https://huggingface.co/NeuroPlato/neuroplato-mouse-finetuned).

## License and credit

Code and weights are released under the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/NeuroPlato/NeuroPlato/blob/main/LICENSE). The training datasets keep their own terms; see [DATA.md](https://github.com/NeuroPlato/NeuroPlato/blob/main/docs/DATA.md#sources-and-terms). The recording extracts keep the terms of their datasets (THINGS-EEG2 and TVSD: CC BY 4.0; THINGS-data: CC0 1.0). Please cite [arXiv:2612.24909](https://arxiv.org/abs/2612.24909).
