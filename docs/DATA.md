# Data

The code repository contains a scored replay, concept illustrations and a template for rendering cortical source estimates. Neural recordings, source cards, model weights, precomputed features and test fixtures are in the [weights repository](https://huggingface.co/NeuroPlato/neuroplato-base) on Hugging Face, which the tables describe.

## 1. What the model reads

A recording enters as a tensor `trials × sensors × samples` together with a **source card** that describes the sensors.
One trial is the response to one presentation of one image, cut from image onset.

| Signal | `signal_type` | Sampling rate | Window after onset | Samples | Time patches | Preparation of a trial |
|---|---|---|---|---|---|---|
| EEG | `eeg` | 250 Hz | 0 to 1 s | 250 | 10 × 100 ms | epoch −0.2 to 1 s, baseline before onset, channels whitened per session with the covariance of post-stimulus samples |
| MEG | `meg` | 200 Hz | 0 to 1 s | 200 | 10 × 100 ms | epochs as released with THINGS-MEG, with Euclidean alignment per participant (the card's `alignment` matrix, applied by the model) |
| MUA | `mua` | 1 kHz | 0 to 200 ms | 200 | 10 × 20 ms | multi-unit activity envelope, baseline of the 100 ms before onset removed per trial |
| LFP | `lfp` | 500 Hz | 0 to 298 ms | 150 | 10 × 30 ms | low-pass 150 Hz, line noise at 50, 100 and 150 Hz removed, baseline removed per trial |
| fMRI | `fmri` | none | none | 1 | 256 cortical patches | one response amplitude per voxel and trial (single-trial estimates) |
| Spikes (mouse Neuropixels) | `spikes` | 100 Hz | 0 to 200 ms | 20 | 10 × 20 ms | per sorted unit the square root of the spike count in 10-ms bins, standardised with the mean and s.d. of the unit's training presentations, clipped to ±8 |
| Calcium | `calcium` | 10 Hz | 0 to 1 s | 10 | up to 128 cortical patches | per neuron one standardised response per presentation (counts: square root first), clipped to ±8, copied into every 100-ms bin whose centre lies in the response window; `valid` is `False` in the other bins |

Calcium trials are read as a batch: whether the input is one value per neuron and where its response window lies are taken
from all trials passed together, as in training. Pass the trials of one recording set-up, with the same response window, in
one call.

For shorter windows, pass a `valid` mask that is `False` where a sample, a sensor or a stretch of time is
missing. Time patches without data are left out by the read-out. The scale of the input is handled inside the model
(EEG is divided by a fixed reference, the other signals by the root mean square of the trial), so do not z-score trials
yourself.

Every quantity that is fitted to data (whitening and alignment matrices, sensor metadata) is estimated without image
labels, from the individual's own recordings.

## 2. Source cards

`neuroplato.Source.from_npz` reads a card of plain arrays with pickle disabled. C denotes sensors and V denotes voxels.

| Field | Shape | Meaning |
|---|---|---|
| `signal_type`, `group`, `name` | strings | signal type, dataset group used for image pooling, and public name |
| `sens_xyz` | C × 3 | sensor position: head coordinates for EEG and MEG, array position for electrodes, MNI coordinates for voxels (all scaled to about ±1) |
| `sens_ori` | C × 3 | sensor orientation for MEG, zeros otherwise |
| `sens_grid` | C × 2 | position of an electrode on its array (MUA, LFP) |
| `sens_kind` | C | 0 EEG electrode, 1 MEG sensor, 2 / 3 / 4 electrode in V1 / V4 / IT; for spikes the area class of the unit: 0 VISp, 1 other visual cortex, 2 LGN, 3 LP, 4 other |
| `sens_erp` | C × 12 | label-free response profile: mean response per time patch over unlabelled trials (10 numbers) and two scale features |
| `sens_tune` | C × 340 | tuning fingerprint of the sensor, available only for EEG and MEG individuals that were part of training |
| `sens_fp` | C × 66 | mouse recordings: functional fingerprint of a neuron or unit (64 ridge weights on a fixed image basis, cross-validated fit, number of images used for the fit / 1000), from image-response pairs of the recording; not computable with this package yet |
| `sens_streams`, `sens_prf` | V × 8 each | fMRI: visual stream and retinotopic region of the voxel (one-hot) |
| `sens_fc` | V × 270 | fMRI: fingerprint of the voxel's response profile |
| `alignment` | C × C | optional whitening matrix applied before the tokenizer (`neuroplato.euclidean_alignment`) |

Spike cards describe sorted units: `sens_xyz` is (probe, 0, depth along the probe), with the depth standardised within the recording,
`sens_kind` the area class. NeuroPlato-XM (tag `v1-xm` of `NeuroPlato/neuroplato-base`) reads mouse spikes as `mua` instead (1 kHz, 200 samples, each 10-ms bin repeated).

Calcium cards describe neurons: `sens_xyz` is the position in units of 300 µm (x and y centred on the field of view,
the third coordinate the depth below the cortical surface, not centred), `sens_kind` is 2. The neurons are grouped into
patches by position inside the model. A recording that was part of training also has a neuron table
`unit_tables/<source>.safetensors` (per-neuron weight rows learnt in training), which `model.source()` loads with the card.

The 21 source cards describe 17 people and two macaques. Each macaque has separate MUA and LFP cards. `model.sources()` lists the available identifiers. `model.source("things-meg/sub-01")` loads a card. Keep the exact channel or voxel ordering of that card.

For THINGS-MEG the example epoch has **201 samples**, including the endpoint. The tokenizer normalizes the full supplied signal and takes 10 patches of 20 samples. The default generated response has **200 samples**. Passing `samples=201` pads the last position with zero for comparison with the reference layout. It does not predict an additional time point. Scoring drops incomplete bins.

For a new recording, the sensor geometry and the appropriate metadata must already be available. Raw-data preprocessing pipelines are outside this inference package. For fMRI, the shared projection alone cannot reproduce a missing participant-specific projection.

## Example recordings

The weights repository holds nine example files. Each file has presentations of a subset of images, a full candidate gallery of image embeddings, trial labels and the measured mean response in scoring bins. `neuroplato examples` reads the index. `load_example` loads the selected file on demand.

| Example ID | Queries × repeats | Candidates | Channels or voxels | Samples | Size |
|:--|--:|--:|--:|--:|--:|
| `things-eeg2/sub-01` | 24 × 80 | 200 | 63 | 250 | 62.7 MB |
| `things-meg/sub-01` | 24 × 12 | 200 | 271 | 201 | 38.3 MB |
| `things-meg/sub-02` | 24 × 12 | 200 | 271 | 201 | 38.3 MB |
| `things-fmri/sub-01` | 48 × 12 | 100 | 17,153 | 1 | 43.4 MB |
| `things-fmri/sub-02` | 48 × 12 | 100 | 18,155 | 1 | 46.0 MB |
| `tvsd-mua/monkey-F` | 24 × 8 | 100 | 1,024 | 200 | 83.3 MB |
| `tvsd-mua/monkey-N` | 24 × 8 | 100 | 960 | 200 | 78.1 MB |
| `tvsd-lfp/monkey-F` | 24 × 8 | 100 | 1,024 | 150 | 65.8 MB |
| `tvsd-lfp/monkey-N` | 24 × 8 | 100 | 960 | 150 | 61.8 MB |

The validation extracts store trials and measured means as float16. The loader converts them to float32 and exposes a validity mask where needed. Set `valid=ex.mask` when embedding the full set of trials. Use the same selection on the mask when subsetting trials. Scoring averages groups of 5 EEG, 4 MEG, 10 MUA or 5 LFP samples. Each fMRI voxel contributes one value per image.

The full THINGS-MEG gallery shares 100 test images with THINGS-fMRI and TVSD. THINGS-EEG2 has a distinct test set. Align recordings by experimental image ID, never by row position or illustrated concept. The demo scores the intersection of the source queries and the target gallery.

## Offline replay

[The replay](../demo/replay.html) uses `demo/results.js`. For each of the 24 EEG queries, the saved record gives a concept label and 80 successive pooling results. Each result contains the one-based rank of the target and the five nearest concept labels with their cosine similarities rounded to three decimals. Ties in displayed scores can follow rounding. Ranking used the full scores.

The results were calculated from THINGS-EEG2 sub-01 with size L. Each presentation was embedded and normalized before averaging. The line chart counts correct first choices across the queries. The offline files contain no trial arrays, source cards, model parameters, neural embeddings or image feature grids.

## EEG and MEG source estimates

The local demo uses a fixed [MNE-Python](https://mne.tools/) minimum-norm inverse on FreeSurfer fsaverage (ico-5), without noise normalization. The template contains responses to unit channel impulses along the outward cortical normal at 5,124 locations (the ico-4 subset of the original source space) and a checksum for each channel layout. It contains no example recordings. WebGL2 interpolates the field onto 20,484 half-inflated vertices. Drag or use arrow keys to rotate, scroll or pinch to zoom, and select a vertex to read the displayed values. The left hemisphere appears above the right. Sources below 20% of the limit and the unlabelled medial wall are grey. Without WebGL2 the viewer uses the original fixed lateral projection.

Values are first returned to sensor units: the EEG operator undoes the session whitening and interpolates very noisy electrodes, and the MEG operator applies the channel scale of the recording. The inverse uses identity noise covariance, loose orientation 0.2, depth weighting 0.8 and λ² = 1/9. EEG uses an average reference and a 63-channel standard montage. Both MEG examples share a 271-channel helmet model. Template geometry, signal preprocessing and approximate head position limit spatial resolution. These maps cannot identify the individual sources responsible for a model decision.

The first 20 ms bin is centred at 10 ms. Early bins are already post-stimulus, so the viewer applies no temporal baseline correction.

The map shows the image contrast in arbitrary units. The viewer subtracts each channel’s mean over images for the current bin, projects the rest and takes the signed amplitude along the cortical normal. Predictions and measurements use separate means. Partial Decode averages use the 24 queries at the same repetition count. Full averages and Encode use all 200 images. Convert uses the shared images.
Red marks positive and blue negative amplitudes. At 1× brightness the symmetric limit is the 99th percentile of the absolute amplitude over labelled cortical locations and time for the selected example, pooled across paired maps. **Difference** shows measurement minus prediction on the same kind of scale, using the 99th percentile of the absolute difference. Brightness divides these limits by the chosen factor. The local Gradio viewer recomputes limits for the selected repetition count. The precomputed Lab holds them fixed across both conversion conditions using the larger limit.

Sensor and source correlations use image contrasts so a shared evoked response cannot inflate agreement. The model and sensor scores are unchanged. Source r uses unquantized signed contrasts at the labelled lateral samples within a bin or pooled over all 50 bins. Only the display fields are quantized to 8 bits.

- **README animation** shows measured responses to one image per recording type, each in the shadow of the turning solid.

Outlines use HCP-MMP1.0 (Glasser et al., 2016), grouped as V1–V3, V4, V3A/B, LO1–3, MT/MST, FFC and IPS1. The template and outlines retain their source terms.

## Sources and terms

The models are trained on 16 datasets, counting THINGS-MEG and THINGS-fMRI separately (v1: 12). Only the first three rows below contribute example recordings to the weights repository. Researchers should obtain full datasets from the original providers. Each source governs its own files.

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
| [Natural Object Dataset](https://openneuro.org/datasets/ds004496) | fMRI, MEG ([ds005810](https://openneuro.org/datasets/ds005810)) and EEG ([ds005811](https://openneuro.org/datasets/ds005811)) | Access and terms on the OpenNeuro pages. |
| [Du et al., 2025](https://doi.org/10.25378/janelia.28797638.v2) | Mouse two-photon calcium imaging | Access and terms on the Janelia Figshare page. Also used by the [fine-tuned mouse decoder](MODEL_CARD_MOUSE.md) and its example; not redistributed. |
| Mouse THINGS Spiking Dataset (MTSD) | Mouse Neuropixels spikes | Recorded for this study. Contact the corresponding authors. |
| [Sensorium 2022](https://gin.g-node.org/cajal/Sensorium2022) | Mouse two-photon calcium imaging | Used in joint pretraining and by the [fine-tuned mouse decoder](MODEL_CARD_MOUSE.md) and its example; not redistributed. Obtain the data from the original source under its terms. [Willeke et al., 2022](https://arxiv.org/abs/2206.08666) |
| [Allen Visual Coding – Neuropixels](https://allensdk.readthedocs.io/en/latest/visual_coding_neuropixels.html) | Mouse Neuropixels spikes | Allen Institute Terms of Use. Used by the [fine-tuned mouse decoders](MODEL_CARD_MOUSE.md) and their example; not redistributed. [Siegle et al., 2021](https://doi.org/10.1038/s41586-020-03171-x) |
| [Sensorium 2023](https://gin.g-node.org/pollytur/sensorium_2023_dataset) | Mouse two-photon calcium imaging, video | CC BY-NC-ND 4.0. Used by the [fine-tuned mouse decoders](MODEL_CARD_MOUSE.md) and their example; not redistributed. [Turishcheva et al., 2023](https://arxiv.org/abs/2305.19654) |
| [Caption Scene Dataset](https://github.com/lishurui0612/caption_scene_dataset) | fMRI | Access the data through the linked Science Data Bank record. The companion repository uses CC BY-NC-ND 4.0. Confirm the terms of the data files separately. |

### Illustrations and attribution

- **THINGS and THINGSplus.** [Hebart et al., 2019](https://doi.org/10.1371/journal.pone.0223792) supplied the stimulus concepts. The experimental photographs are excluded. The pictures in `demo/concepts/`, `examples/images/` and the demo gallery are display copies of the [THINGSplus CC0 subset](https://things-initiative.org/) from [Stoinski, Perkuhn and Hebart, 2024](https://doi.org/10.3758/s13428-023-02110-8). Some were resized and recompressed. They illustrate the concepts, and were never substituted for the test gallery in scoring.
- **Derived displays.** EEG ranks and response visualizations use the source datasets credited above. The examples select test trials, normalize responses, pool repetitions or time bins and display predictions next to measured responses. The scores, maps and animations were computed for this project. The data providers do not endorse the model.
- **Licenses.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The code license does not relicense data or third-party assets.
- **Vision encoder.** New images use the separately distributed OpenCLIP ViT-H/14 encoder in [IP-Adapter](https://huggingface.co/h94/IP-Adapter/tree/main/models/image_encoder). Check that distribution’s terms before reuse.
