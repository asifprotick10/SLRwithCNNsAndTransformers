# Word-level sign language recognition on WLASL

ELE588 course project. The project recognises single American Sign Language signs (one word, or *gloss*, per video) on WLASL,
using a video-level split of the videos that are still available. The notebooks in this folder reproduce everything, from the data
split to the final figures, when they are run in order.

**Main result.** Models that see *where the body and hands are* outperform models that look at the pixels. Late fusion of MediaPipe
landmarks and pose images reaches **67.7 ± 1.2 % top-1 / 87.6 % top-5 on WLASL100** and **31.5 ± 0.8 % / 62.8 % on WLASL2000
(1,886 glosses)**. Re-trained on exactly the same split and frames, VKNet reaches 57.0 % and I3D 41.5 % on WLASL100.

All accuracies are per test video. "±" is the standard deviation over 3 seeds (42, 43, 44), divided by n. Chance is 1 % for WLASL100
and 0.05 % for WLASL2000.

## Folder layout

| Path | Contents |
|---|---|
| `01_…` – `19_….ipynb` | The pipeline, in run order (table below) |
| `videos/` | Location of the raw WLASL videos, as `<video_id>.mp4` (empty in the submission) |
| `reallife_videos/` | Location of new recordings for notebooks 17–19 (empty in the submission) |
| `collages/` | Output of notebook 19 (empty in the submission) |
| `WLASL_v0.3.json` | Official WLASL metadata: glosses, video ids, signer ids, person boxes |
| `split_wlasl100.json`, `split_wlasl2000.json` | The splits used for all experiments (notebook 01 rebuilds them identically) |
| `extraction_log.jsonl`, `extraction_summary.csv` | Per-video log and frame counts of the extraction (notebook 02) |
| `results.csv` | Every result in this README, one row per model and seed; notebooks replace their own rows when re-run |
| `figures/` | All figures, as `.pdf` (fonts embedded) and `.svg` (editable text) |
| `pretrained/` | Location of the I3D ImageNet + Kinetics-400 weights, which notebook 14 downloads automatically (see below) |
| `executed/` | Executed copies of the runs with other settings (extraction types, WLASL2000, frames per video T) |
| `baseline/` | The earlier frame-level study that motivated the video-level split (see the end of this file) |
| `requirements.txt` | Python packages |

Everything else (frames, features, checkpoints, logs) is created by the notebooks next to them. The notebooks keep the outputs of the
reported runs, so all results can be read without running anything.

## Setup

1. **Python 3.11** and the packages are installed with:
   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
   .venv/bin/python -m ipykernel install --user --name slr --display-name "Python (SLR)"
   ```
   MediaPipe must be version **0.10.14**: the code uses the `mediapipe.solutions` API, which later releases removed.
2. **Videos.** The WLASL videos are expected in `videos/` as `videos/<video_id>.mp4` (11,292 of the 21,083 videos listed in
   `WLASL_v0.3.json` were available; the rest are no longer online). Another location can be used by setting the environment
   variable `WLASL_VIDEOS=/path/to/videos` before Jupyter is started; every notebook that reads raw videos uses it.
3. **Pretrained I3D weights.** Notebook 14 downloads `i3d_rgb_imagenet_kinetics400.pt` (about 49 MB, `models/rgb_imagenet.pt` of the
   public repository piergiaj/pytorch-i3d) into `pretrained/` the first time it runs, and checks it against the SHA-256 of the file
   used for the reported results. No manual step is needed. The Kinetics-400 weights of VKNet (notebook 15) are downloaded by
   torchvision in the same way.
4. **Hardware used:** Linux, NVIDIA RTX 6000 Ada (48 GB), 16 CPU threads, 125 GB RAM. WLASL100 needs far less; WLASL2000 needs up to
   about 60 GB of RAM in notebook 07. Disk: the three frame datasets take 1.6, 4.5 and 5.0 GB.
   Notebooks 02 and 07 run MediaPipe in 16 parallel processes (`WORKERS`) using Linux's `fork`. On Windows, notebook 02 runs in a
   single process with `WORKERS = 0`, and notebook 07 requires Linux or WSL.

## Running the notebooks

Each notebook is opened with the **Python (SLR)** kernel and run from top to bottom (*Run All*), in the order below. Each notebook
only needs the outputs of the notebooks above it. Without Jupyter's interface, a notebook can be run with:
```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 04_step0_resnet_crossfit.ipynb
```
All random choices use fixed seeds and the GPU code runs in deterministic mode, so re-running gives the same splits, frames and numbers.

| # | Notebook | What it does | Runtime (WLASL100) |
|---|---|---|---|
| 01 | `make_split` | Video-level train / val / test split for WLASL100 and WLASL2000; figures of the between-class (videos per gloss) and within-class (videos per signer) imbalance | seconds |
| 02 | `extraction_datasets` | Decodes every video once into three frame datasets: `extractionstrict`, `extractionmedium`, `extractioneasy` (all 11,184 split videos) | ~60 min, 16 processes |
| 03 | `extraction_visualization` | Figures explaining the extraction: frame selection, background removal, crop vs resize | ~30 s |
| 04 | `step0_resnet_crossfit` | Step 0: ResNet-50 frame classifier (layer4 + classifier trained), 5-fold cross-fitting by gloss | ~8 min |
| 05 | `step0_features` | 2048-d ResNet-50 feature for every frame: frozen ImageNet, and tuned (cross-fitted) | ~1 min |
| 06 | `step1_transformer` | Step 1: temporal Transformer on 16 frames per video | ~1 min |
| 07 | `step2_3_hands_landmarks` | MediaPipe Hands + Pose on the original videos: hand crops (+ ResNet-50 features) and body / hand landmarks | ~5 min |
| 08 | `step2_3_transformer` | Steps 2–3: full frame + hands, + landmarks (mid fusion), hands only, landmarks only | ~2 min |
| 09 | `step4a_remove_appearance` | Step 4a: each video's mean feature subtracted / frame differences | a few min |
| 10 | `step4b_signer_adversarial` | Step 4b: signer-adversarial training (gradient reversal) | a few min |
| 11 | `step4c_appearance_augmentation` | Step 4c: 4 appearance-augmented copies of every frame and hand crop | ~8 min |
| 12 | `step4d_pose_images` | Step 4d: skeleton images of body and hands → frozen ResNet-50 → Transformer | ~2 min |
| 13 | `step3b_late_fusion` | Step 3b: late fusion of the trained streams, weights chosen on val (**the best model**); needs 06, 08 and 12 | < 1 min |
| 14 | `step5_i3d` | I3D baseline, pretrained (ImageNet + Kinetics-400) and from scratch, official WLASL recipe (64,000 steps) | ~3.2 h per run |
| 15 | `step5_vknet` | VKNet baseline (NLA-SLR's video + keypoint network), Kinetics-400 pretrained and from scratch | ~1 h per run |
| 16 | `step6_results_figures` | Results figures: results ladder, frames per video T, where the best model fails | seconds |
| 17 | `reallifetest` | Recognises signs in **new recordings** with the best model; lists the glosses it is most confident about | ~10–30 s per video |
| 18 | `backgroundremoverealvideos` | Saves a background-removed copy `<name>_bkremoved.mp4` of each video in `reallife_videos/` | seconds per video |
| 19 | `collages` | 2 × 2 video collages: two WLASL signers above, two new recordings of the same gloss below | seconds |

Notebooks 13–15 are independent of each other; 16–19 only need 13 (and new recordings for 17–19).

## Other settings

The first code cell of each notebook holds its settings. A setting is changed either by editing its default value there or by
setting the environment variable before the notebook is run (e.g. `WLASL_DATASET=extractionstrict jupyter nbconvert …
--output executed/<name>_extractionstrict_wlasl100.ipynb`).

| Setting | Notebooks | Values |
|---|---|---|
| `WLASL_DATASET` | 04–08, 12, 13 | `extractionmedium` (default), `extractionstrict`, `extractioneasy` |
| `WLASL_SUBSET` | 04–08, 12, 13 | `100` (default) or `2000` (the 1,886-gloss split) |
| `STEP0_FEATURES` | 05 | `frozen,tuned` (default); `frozen` for WLASL2000, which has no step-0 cross-fit |
| `STEP1_T`, `STEP1_FEATURES` | 06 | frames per video (default 16; 20, 24, 28, 32 were also run with `STEP1_FEATURES=frozen`) |
| `STEP5_INITS` | 14, 15 | `pretrained,scratch` (default), or one of them |
| `WLASL_VIDEOS` | 01–03, 07, 11, 17, 19 | folder of the raw videos (default `videos`) |
| `MIRROR` (in the notebook) | 17 | `True` when the camera app mirrored the recording |

* **Other extraction type** (WLASL100): notebooks 04, 05, 06, 07, 08, 12 and 13 are run with `WLASL_DATASET=extractionstrict`
  (or `extractioneasy`).
* **WLASL2000**: notebook 05 is run with `STEP0_FEATURES=frozen` and 06 with `STEP1_FEATURES=frozen`, followed by 07, 08, 12 and 13,
  all with `WLASL_SUBSET=2000` (about 1 h 55 min in total, 43 min of it in notebook 07). Notebooks 04, 09–11, 14 and 15 were run on
  WLASL100 only.
* **New recordings**: the videos are placed in `reallife_videos/` (any format FFmpeg reads: `.mp4`, `.avi`, `.mov`, …). When a file
  is named after the gloss that is signed (`cow.mp4`, `cow2.mp4`), the prediction is checked against it. Each recording should
  contain one sign, with the upper body and both hands visible. The model only knows the 100 WLASL100 glosses. For notebook 19, the
  list `COLLAGES` holds the WLASL video ids and the file names of the recordings.

**I3D note.** Notebook 14 trains for the official 64,000 steps without early stopping. The reported pretrained run was stopped at
epoch 337 (of 548) because its learning rate had decayed to ~6e-9 by epoch ~150 and validation stayed flat; the best-val checkpoint
(epoch 106) is reported, which is what a full run also reports unless validation improves later. The scratch number comes from an
earlier 100-epoch run of the same recipe (best epoch 70), so a full 64,000-step run may differ slightly.

## Results

### The experiment ladder (WLASL100, `extractionmedium`, test)

| Step | Model | Top-1 | Top-5 |
|---|---|---|---|
| 0 | ResNet-50 frame classifier + frame averaging (1 seed) | 16.6 | 30.0 |
| 1 | Frozen ResNet-50 features + Transformer, T = 16 | 20.4 ± 1.4 | 42.3 |
| 1 | Tuned (cross-fitted) features + Transformer | 16.1 ± 1.1 | 29.9 |
| 1 | T = 20 / 24 / 28 / 32 | 18.7–20.6 | – |
| 2 | Full frame + hand crops | 25.7 ± 0.6 | 50.8 |
| 3 | Full frame + hands + landmarks (mid fusion) | 28.2 ± 1.7 | 53.9 |
| 3 | Landmarks only | 66.7 ± 3.0 | 84.1 |
| 4a | Minus video mean / frame differences | 18.3 ± 0.6 / 7.1 ± 0.6 | 35.4 / 18.5 |
| 4b | Signer-adversarial | 26.9 ± 0.7 | 52.7 |
| 4c | Appearance augmentation | 27.1 ± 2.6 | 56.3 |
| 4d | Pose images (body + hand skeletons) | 51.6 ± 1.1 | 75.0 |
| **3b** | **Late fusion: landmarks + pose images** | **67.7 ± 1.2** | **87.6** |
| 3b | Late fusion: landmarks + pose images + full frame + hands | 68.0 ± 1.7 | 87.4 |

Why the image models stay low: for a held-out video, its nearest training video in frozen ResNet-50 feature space is the same
**signer** 89 % of the time but the same **word** only 17 % (landmark features: 54 % / 27 %).

### Extraction types and WLASL2000 (test top-1)

| Model | strict (WLASL100) | medium (WLASL100) | easy (WLASL100) | medium (WLASL2000) |
|---|---|---|---|---|
| Step 1: frozen ResNet-50 + Transformer | 17.1 ± 1.5 | 20.4 ± 1.4 | 22.8 ± 1.5 | 5.4 ± 0.1 |
| Step 2: full frame + hands | 22.8 ± 1.5 | 25.7 ± 0.6 | 26.1 ± 1.6 | 7.6 ± 0.2 |
| Step 3: + landmarks (mid fusion) | 25.6 ± 1.6 | 28.2 ± 1.7 | 27.3 ± 0.6 | 9.3 ± 0.4 |
| Landmarks only | 57.5 ± 0.7 | 66.7 ± 3.0 | 66.7 ± 3.0 | 30.1 ± 0.7 |
| 4d: pose images | 45.8 ± 1.8 | 51.6 ± 1.1 | 51.6 ± 1.1 | 18.5 ± 0.3 |
| **3b: landmarks + pose images** | **59.2 ± 0.9** | **67.7 ± 1.2** | **67.7 ± 1.2** | **31.5 ± 0.8** (top-5 62.8) |

`strict` keeps ~13 frames per video instead of ~39 and is worse for every model. `easy` equals `medium` for every landmark and pose
model (same frames; their inputs come from the original videos).

### State-of-the-art models on the same split and frames (WLASL100, 1 seed)

| Model | Initialised from | Top-1 | Top-5 |
|---|---|---|---|
| **This project: landmarks + pose images (3 seeds)** | ImageNet (frozen) | **67.7** | **87.6** |
| VKNet (S3D, RGB + keypoint heatmaps) | Kinetics-400 | 57.0 | 83.9 |
| VKNet | scratch | 53.4 | 76.7 |
| I3D (RGB) | ImageNet + Kinetics-400 | 41.5 | 69.4 |
| I3D | scratch | 23.8 | 49.2 |

* No WLASL-trained checkpoints are used: the official ones were trained on videos that are in this test set.
* VKNet as run here: MediaPipe keypoints (as in the other models) instead of HRNet, no language parts, one training stage, 60 epochs,
  learning rate 1e-4 and BatchNorm momentum 0.1 (the official 1e-3 / 0.001 did not train in one stage).
* Published numbers (I3D 65.9 %, NLA-SLR 91.5 % on WLASL100) use the official split with all its videos and are not directly comparable.

## Figures (`figures/`)

| Figure | Notebook | Shows |
|---|---|---|
| `split_videos_per_gloss` | 01 | Between-class imbalance: videos per gloss |
| `split_videos_per_signer_wlasl100` | 01 | Within-class imbalance: videos per signer for 10 random WLASL100 glosses |
| `three_datasets_*` | 02 | One video in the three frame datasets |
| `extraction_frames_*`, `extraction_timeline_*`, `segmentation_examples`, `crop_comparison` | 03 | Frame selection, background removal, crop vs resize |
| `step0_curves_*`, `step1_curves_*`, `step2_3_curves_*` | 04, 06, 08 | Training curves |
| `hand_crops_examples_*`, `step4c_augmentation_examples`, `step4d_pose_images_examples_*` | 07, 11, 12 | Model inputs |
| `step3b_fusion_weights_*` | 13 | Validation accuracy vs fusion weight |
| `results_ladder_wlasl100`, `results_t_sweep_wlasl100`, `results_imbalance_analysis_wlasl100` | 16 | Results figures |
| `reallife_<video>` | 17 | New recordings: frames, pose images and top-5 words (not included) |

## Baseline study (`baseline/`)

`baseline/` contains the earlier frame-level pipeline:
- `videotoframeextraction.ipynb`: the frame extraction; same frame rule as `extractionstrict`, but no crop.
- `executed_trainAttn_framesplit.ipynb`: a ResNet-50 + Transformer image classifier with an adversarial discriminator, trained on
  single frames, with a random 80/20 split over **frames**.
- `training_videosplit.ipynb` / `executed_trainAttn_videosplit_wlasl100.ipynb`: the same model on the WLASL100 video-level split.

| Run | Split | Test accuracy |
|---|---|---|
| `executed_trainAttn_framesplit.ipynb` | random 80/20 over frames, 1,960 glosses | 83.1 % (frames) |
| `executed_trainAttn_videosplit_wlasl100.ipynb` | WLASL100 video-level split | 11.0 % (frames), 10.9 % top-1 / 23.8 % top-5 (videos) |

With a frame-level split, frames of the same video end up in both training and test, so the model recognises the video (signer,
clothing, framing) instead of the sign. For this reason all further work uses the video-level splits. The baseline notebooks are
records of those runs: they use the paths of the machine they ran on and the earlier single frame folder (`extracted/`), so they are
not meant to be re-run from this folder.
