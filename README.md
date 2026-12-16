# From Pixels to Language — CUB-200-2011

CSE 485/488 Deep Learning project: one visual encoder used for
(1) bird species classification, (2) image colorization and (3) image captioning
on CUB-200-2011 with captions.

Current state: **Milestone 1** — data preparation (Task 1.1) and the
from-scratch CNN encoder for classification (Task 1.2); **Milestone 2** — image
colorization (Task 2.1) and image captioning (Task 2.2).

## Project structure

```
configs/                     run settings (YAML)
  cls_scratch.yaml           from-scratch encoder training
  tune_scratch.yaml          grid / random search
  cap_swin.yaml              captioning, Swin-B encoder (main model)
  cap_scratch.yaml           captioning, from-scratch ResNet encoder (baseline)
  color_unet_gan.yaml        colorization, ResNet-34 U-Net then GAN
notebooks/                   experiments and the Kaggle runner (not part of the main code)
splits/                      fixed validation split and normalisation stats
src/
  data/                      datasets, transforms, train/val split, loaders
  models/                    encoders (scratch_resnet, alexnet, vgg, swin), classifier, registry, checkpoints
  captioning/                captions: text/vocabulary, feature cache, attention LSTM decoder, metrics
  colorization/              Lab conversion, gray/color data, U-Net and PatchGAN, training, metrics, inference
  training/                  training loop
  tuning/                    grid and random search
  evaluation/                metrics and checkpoint evaluation
  visualization/             plots, Grad-CAM, caption examples and attention maps
  tracking/                  experiment tracking (MLflow; Weights & Biases optional)
  cli.py                     command line entry point
reports/figures/             figures used in the report
outputs/                     run results (not committed)
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Experiments are tracked with MLflow in a local store (`outputs/mlflow.db`), so no account
is needed. Use `--set tracking.backend=none` to skip tracking, or `tracking.backend=wandb`
to log to Weights & Biases instead.

Data:
- Training/validation images come from Task 1.1 (`src/data/original`, `src/data/processed/augmented`),
  already in the repository.
- The test split (`Multimodal-Fatima/CUB_test`, 5,794 images) is downloaded from Hugging Face
  automatically the first time it is used.

All commands are run from the repository root.

## Task 1.2 — from-scratch CNN encoder

**Model.** ResNet-18-style encoder written from scratch and trained from random weights:
a stem of three 3×3 convolutions, 4 stages of 2 residual blocks, global average pooling,
then dropout and a linear layer for the 200 classes. Default width is half of
ResNet-18 (channels 32-64-128-256, 2.85M parameters); `model.width_mult=1.0` gives
the standard widths (11.3M). The encoder returns the feature maps of every stage
(`c1`..`c5`) so it can be reused for colorization and captioning.

**Data.** 5 original images per class (1,000) are held out for validation, grouped by
`original_id` so augmented copies of a validation image never appear in training.
Training uses either the originals only (4,989 images) or the originals plus the
Task 1.1 augmented copies (13,396 images), set by `data.use_offline_augmented`.

### Training

```bash
# Run A: originals only (default config)
python -m src.cli train --task classification --config configs/cls_scratch.yaml

# Run B: originals + augmented copies
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --set experiment.name=scratch_B_augmented data.use_offline_augmented=true
```

Any config value can be changed with `--set key=value`. Each run writes
`outputs/classification/<name>/` with `best.pt`, `history.json`, `curves.png` and `config.yaml`.

### Hyperparameter tuning

```bash
python -m src.cli tune --task classification --config configs/tune_scratch.yaml --method grid
python -m src.cli tune --task classification --config configs/tune_scratch.yaml --method random
python -m src.cli compare-tuning --task classification --results-dir outputs/tuning

# Train with the best hyperparameters found
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --best-from outputs/tuning --set experiment.name=scratch_A_originals
```

### Evaluation, Grad-CAM, comparison and inference

```bash
python -m src.cli evaluate --task classification \
    --checkpoint outputs/classification/scratch_A_originals/best.pt --split test

python -m src.cli gradcam --task classification \
    --checkpoint outputs/classification/scratch_A_originals/best.pt --split test

python -m src.cli compare-runs --task classification \
    --runs outputs/classification/scratch_A_originals outputs/classification/scratch_B_augmented \
    --names "A: originals" "B: + augmented copies"

python -m src.cli predict --task classification \
    --checkpoint outputs/classification/scratch_A_originals/best.pt --image path/to/bird.jpg
```

### Experiment tracking

Every run logs its config, per-epoch metrics and plots to MLflow. To browse and compare runs:

```bash
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

then open http://127.0.0.1:5000. Tuning trials are tagged `group=tune_grid` / `tune_random`.

### Running on Kaggle

Open `notebooks/kaggle_train_scratch.ipynb` on Kaggle, enable a GPU and internet,
add the secret `GITHUB_TOKEN`, then use *Save & Run All*. The notebook clones the
repository and runs the CLI commands above; results, including the MLflow store,
are saved in the notebook output (`/kaggle/working/outputs`).

### Resuming an interrupted run

Each run keeps `last.pt` (full training state, removed when training finishes) next to `best.pt`.
To continue on any machine, copy those files and `history.json` into one folder and set `train.resume_from`:

```bash
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --set train.resume_from=path/to/last.pt
```

Use `best.pt` if `last.pt` is not available: training continues from that epoch with a new optimizer.
Keep the same `train.epochs` and `data.batch_size` so the learning rate schedule stays on track.

### Quick local check (CPU)

```bash
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --set experiment.name=smoke train.epochs=1 train.max_batches=3 \
          data.num_workers=0 data.batch_size=16 tracking.backend=none
```

## Task 2.1 — image colorization

**Model.** A U-Net whose encoder is an ImageNet **ResNet-34**. It gets the lightness of a photo
(the L channel of the Lab color space) and predicts the two color channels (a, b). Stage 1 trains
it with an L1 loss; stage 2 fine-tunes it against a PatchGAN discriminator (loss = GAN + 100 × L1).

**Data.** [`csr/Image-Colorization`](https://huggingface.co/datasets/csr/Image-Colorization), a
general photo set (not CUB). The first run downloads about 750 MB into `outputs/colorization_data`.
Duplicate photo ids are removed, then the photos are split 80/10/10.

### Training, evaluation and inference

```bash
python -m src.cli train --task colorization --config configs/color_unet_gan.yaml

# Stage 1 only (no GAN)
python -m src.cli train --task colorization --config configs/color_unet_gan.yaml --set stage2.epochs=0

# ab L1, PSNR, SSIM, LPIPS and colorfulness next to the "leave it gray" baseline, with example pictures
python -m src.cli evaluate --task colorization \
    --checkpoint outputs/colorization/C0_resnet34_unet_gan/generator_gan.pt --split test

python -m src.cli predict --task colorization \
    --checkpoint outputs/colorization/C0_resnet34_unet_gan/generator_gan.pt \
    --image path/to/photo.jpg --output colorized.png
```

A run writes `outputs/colorization/<name>/` with `generator_l1.pt`, `generator_gan.pt`, the history
and curves of both stages, `progress/` pictures and `config.yaml`, and is tracked in MLflow (group
`colorization`). The recorded run took about 1.3 hours on a Kaggle T4; it was made with
`notebooks/colorization-unet-gan.ipynb`, which the code in `src/colorization/` was ported from.
Checkpoints written by the notebook work with `evaluate` and `predict`.

Quick local check (needs the downloaded data):

```bash
python -m src.cli train --task colorization --config configs/color_unet_gan.yaml \
    --set experiment.name=smoke stage1.epochs=1 stage2.epochs=1 train.max_batches=2 train.batch_size=4 \
          data.max_per_split=16 data.num_workers=0 model.pretrained=false tracking.backend=none
```

### Results

Test split of the colorization set, 398 photos (run C0):

| Model | ab L1 | PSNR (dB) | SSIM | LPIPS | Colorfulness (real photos: 43.0) |
|---|---|---|---|---|---|
| Gray photo, no color | 0.0875 | 22.76 | 0.9315 | 0.2288 | 0.0 |
| Stage 1 (L1) | 0.0757 | 23.78 | 0.9366 | 0.1768 | 19.2 |
| Stage 2 (GAN) | 0.0840 | 22.55 | 0.9152 | 0.1805 | 33.3 |

## Task 2.2 — image captioning

**Model.** A visual encoder trained for classification is **frozen** and its last feature map
is handed to an LSTM decoder with soft attention ("Show, Attend and Tell", Xu et al., 2015).
The map is a grid of region vectors (Swin-B at 384 px: 12×12 regions × 1024 channels). For each
word the decoder scores every region against its hidden state, averages the regions with those
weights (the attention) and predicts the next word from the previous word and that context.
Captions are generated word by word (autoregressively) with greedy decoding or beam search.

- Main model: the team's fine-tuned **Swin-B** classifier as encoder (`configs/cap_swin.yaml`).
- Baseline: the **from-scratch ResNet** of Task 1.2, Run B (`configs/cap_scratch.yaml`).
  Same decoder and training, so the difference shows what a pretrained encoder brings.

**Data.** Each CUB image has 10 human captions. Captions are lowercased and split into words;
words seen fewer than 5 times in training become `<unk>` (vocabulary 1,147 words), and
captions are cut at 32 words (longer than 99% of them). Train/val use the classification split
(4,989 / 1,000 originals, ~50k / 10k captions); test is the Hugging Face split (5,794 images).
The encoder is frozen, so its features are extracted once per split and cached
(`features.cache_dir`); the decoder then trains on the cached features.

**Metrics** (all against the 10 references of each image, computed as in the COCO caption
evaluation code):
- **BLEU-1..4**: n-gram precision with a brevity penalty. BLEU-1 checks the words, BLEU-4 also
  word order. On CUB it is high even for generic captions ("this bird has ..."), so it is read
  together with CIDEr-D.
- **ROUGE-L**: F-score of the longest common subsequence with the best-matching reference.
- **CIDEr-D**: TF-IDF weighted n-gram similarity; words shared by all captions count little and
  image-specific details ("yellow crown") count a lot. Used to pick the best epoch.

### Training, evaluation and inference

The encoder checkpoint is a classifier `best.pt` (for Swin: Drive `Phase1/Final.pt`).

```bash
python -m src.cli train --task caption --config configs/cap_swin.yaml \
    --set encoder.checkpoint=checkpoints/swin_final.pt
python -m src.cli train --task caption --config configs/cap_scratch.yaml \
    --set encoder.checkpoint=path/to/scratch_B_augmented/best.pt

# Test scores, predictions.csv, examples.png and attention maps (default beam 3; --beam-size 1 = greedy)
python -m src.cli evaluate --task caption \
    --checkpoint outputs/captioning/caption_swin/best.pt --split test

python -m src.cli compare-runs --task caption \
    --runs outputs/captioning/caption_swin outputs/captioning/caption_scratch_resnet \
    --names "Swin-B" "scratch ResNet"

python -m src.cli predict --task caption --checkpoint outputs/captioning/caption_swin/best.pt \
    --image path/to/bird.jpg --attention-out attention.png
```

Each run writes `outputs/captioning/<name>/` with `best.pt`, `vocab.json`, `history.json`,
`curves.png` and `config.yaml`, and is tracked in MLflow (group `captioning`).
On Kaggle, use `notebooks/kaggle_train_caption.ipynb` (it downloads the Swin checkpoint and
needs the Task 1.2 notebook output, or any dataset holding `scratch_B_augmented/best.pt`, as an input).

### Results

Both decoders were trained on a Kaggle T4 with the settings in the configs. Early stopping (patience 6
on validation CIDEr-D) ended training after 13 epochs for Swin (best: epoch 7) and 11 epochs for the
scratch ResNet (best: epoch 5). Training the decoders took about 18 and 9 minutes, after a one-time feature extraction.

Test split, 5,794 images, each compared with its 10 human captions:

| Encoder | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Words used | Distinct captions |
|---|---|---|---|---|---|---|---|
| **Swin-B** (fine-tuned) | beam 3 | 0.923 | **0.681** | **0.759** | **0.849** | 65 | 244 |
| Swin-B (fine-tuned) | greedy | 0.918 | 0.548 | 0.649 | 0.552 | 93 | 1,744 |
| Scratch ResNet (Task 1.2) | beam 3 | 0.916 | 0.662 | 0.747 | 0.746 | 49 | 113 |
| Scratch ResNet (Task 1.2) | greedy | 0.903 | 0.529 | 0.637 | 0.483 | 73 | 889 |

Generated captions average 12–13 words; the human captions average 15.3.

**What the results show**
- **Encoder.** With the same decoder, the pretrained and fine-tuned Swin-B beats the
  from-scratch ResNet on every metric: CIDEr-D is 0.10 higher with beam search and 0.07 higher
  with greedy decoding. Its features separate the birds better, so the decoder gets more reliable colours and parts to describe.
- **Decoding.** Beam search raises every score, CIDEr-D most (0.55 → 0.85 for Swin), but it makes
  the captions much less varied. Only 244 different sentences are produced for 5,794 images,
  compared with 1,744 for greedy decoding. Beam search prefers the most probable sentence, and on
  CUB that is a template many annotators also used: "this bird has wings that are *colour* and has
  a *feature*". The colours are usually right, but rarer details are dropped, such as the red crown
  of the sparrow in the examples. The metrics reward the template because it matches some
  of the 10 references of almost every image.
- **BLEU-1 is above 0.90 for every model**, so it barely separates them; even a 2-epoch model with
  nonsense captions reached 0.74. CIDEr-D down-weights words that appear in every caption ("this",
  "bird", "has"), which is why it is used to choose the best epoch.
- **Attention.** For content words ("wings", "long", "bill") the decoder attends to the bird; for
  function words ("this", "are", "and") it puts its weight on the background, because those words
  come from the language model and need no visual input.
- **Training curves.** Validation loss reaches its minimum at epoch 7 and then rises while
  training loss keeps falling (overfitting). Validation CIDEr-D jumps between epochs, likely
  because greedy captions switch between a few templates.

Figures (in `reports/figures/task2_2/`):

| | |
|---|---|
| Validation curves, both encoders | `caption_run_comparison.png` |
| Training curves per run | `caption_swin_curves.png`, `caption_scratch_curves.png` |
| Test captions vs. human captions | `caption_swin_test_examples_beam3.jpg`, `caption_swin_test_examples_greedy.jpg`, `caption_scratch_test_examples_beam3.jpg` |
| Attention per generated word | `caption_swin_attention_1.jpg`, `caption_swin_attention_2.jpg` |

### Benchmark against published results

The published numbers below come from papers that also caption the CUB-200-2011 images with the
Reed et al. (2016) descriptions. Hendricks et al. report on the standard CUB test split, like us;
Chen et al. do not state their split in the parts we could check. Scores are on the
×100 scale the papers use (our CIDEr-D 0.849 = 84.9).

| Model | Encoder | References per image | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr(-D) |
|---|---|---|---|---|---|---|
| Hendricks et al. 2016, "Description" baseline | compact bilinear CNN fine-tuned on CUB (84% acc.) | 5 | – | – | – | 42.0 |
| Hendricks et al. 2016, "Explanation" (class-conditioned) | same | 5 | – | – | – | 56.7 |
| Chen et al. 2017, CNN-RNN fine-tuned on CUB | pretrained CNN | not stated | 91.3 | 59.0 | 69.7 | 61.1 |
| **Ours, Swin-B + attention LSTM, beam 3** | Swin-B fine-tuned on CUB | 10 | 92.3 | 68.1 | 75.9 | 84.9 |
| Ours, scratch ResNet + attention LSTM, beam 3 | trained from scratch | 10 | 91.6 | 66.2 | 74.7 | 74.6 |

Sources:
- Hendricks et al., *Generating Visual Explanations*, ECCV 2016, Table 1 (METEOR / CIDEr).
- Chen et al., *Show, Adapt and Tell*, ICCV 2017, Table 1, row "Fine-tuning", which is their
  in-domain upper bound for CUB.

**Why the comparison is only approximate**
- **Number of references.** We score against all 10 captions per image; Hendricks et al. used 5.
  BLEU, ROUGE-L and CIDEr-D all rise when there are more references to match, so our numbers are
  not directly comparable and are likely inflated relative to theirs.
- **Encoders.** The papers use 2016–2017 CNNs, while ours is a Swin-B transformer fine-tuned on
  CUB. Our from-scratch baseline still scores above them, which points to the reference count and
  the evaluation details as a large part of the gap, not just the encoder.
- **Decoding and metric details.** Hendricks et al. report CIDEr; we report CIDEr-D, which adds
  clipping and a length penalty and is usually a little lower.

What carries over: the same ordering appears in the published results and ours. In-domain training
on CUB, a stronger encoder, and conditioning on what the bird is (class information in Hendricks
et al.) all raise CIDEr. Like those models, ours mostly describes colours and body parts in a few
sentence patterns.

Quick local check (CPU):

```bash
python -m src.cli train --task caption --config configs/cap_scratch.yaml \
    --set encoder.checkpoint=path/to/best.pt experiment.name=smoke features.tag=smoke \
          encoder.max_batches=3 train.epochs=1 train.max_batches=5 data.num_workers=0 tracking.backend=none
```
