# Pixel-Level Insulator Fault Diagnosis

Research code for **A Soft Computing-Driven Framework for Pixel-Level Insulator Fault Diagnosis and Mask-Based Visual Condition Characterization for Industry 5.0 Power Line Inspection** (Applied Soft Computing).

This repository provides the proposed MQOM, MCCGA and MLF implementations and the baseline and proposed model configurations. It extends the Mask RT-DETR implementation in PaddleDetection; the original framework and evaluation tools are obtained separately.

## Installation

Recorded environment: Ubuntu 20.04, Python 3.8.10, NVIDIA RTX 3090, PaddlePaddle GPU 3.0.0b1. Install a compatible PaddlePaddle GPU build using the official installation instructions. The original PaddleDetection revision recorded on the experiment server is `8377e846439a709f5ab3ac6948d768221b5cf1e6`.

```bash
RELEASE=/absolute/path/to/this/repository
git clone https://github.com/PaddlePaddle/PaddleDetection.git
cd PaddleDetection
git checkout --detach 8377e846439a709f5ab3ac6948d768221b5cf1e6
python -m pip install -r "$RELEASE/requirements.txt"
python -m pip install --no-deps -e .
cp -R "$RELEASE/ppdet/." ppdet/
cp "$RELEASE/tools/train.py" tools/train.py
cp -R "$RELEASE/configs/asoc" configs/
```

Use a separate clean checkout for the original baseline. The provided overlay enables all three proposed modules.

## Dataset

The IDRD images, annotations and original splits are available at [IDRD-Dataset](https://github.com/meltingCui/IDRD-Dataset). Prepare the COCO-format data according to the paper, using the original splits of 500/144/160 images and the training-only augmentation to 2,000 training images. The configuration uses:

```text
dataset/IDRD/
  train/
  val/
  test/
  annotations/
    instances_train.json
    instances_val.json
    instances_test.json
```

Modify the dataset paths in `configs/asoc/proposed.yml` as needed. The paper describes the external CID and Magnetic Tile datasets and their split counts. This release focuses on the main IDRD model; it does not duplicate the raw datasets or include the exact external-dataset split manifests.

## Training and evaluation

```bash
python tools/train.py -c configs/asoc/proposed.yml --eval
python tools/eval.py -c configs/asoc/proposed.yml \
    -o weights=output/asoc_proposed/best_model.pdparams
python tools/infer.py -c configs/asoc/proposed.yml \
    -o weights=output/asoc_proposed/best_model.pdparams \
    --infer_img=/path/to/image.jpg
```

The main configuration uses 150 epochs, batch size 8, AdamW and 640 × 640 evaluation inputs. The default evaluation split is validation; for IDRD test-set evaluation, change `EvalDataset.image_dir` to `test` and `EvalDataset.anno_path` to `annotations/instances_test.json`. Select the checkpoint corresponding to the reported experiment. No trained checkpoints are included.

For the module-free baseline, use a clean upstream checkout with the supplied seed-aware training entry point and run `python tools/train.py -c configs/asoc/baseline.yml --eval`. Do not copy the proposed model overlay into the baseline checkout. The following schedule was used for the controlled 30-epoch continuation, initializing each variant from the same baseline checkpoint rather than resuming optimizer state:

```yaml
epoch: 30
pretrain_weights: /path/to/baseline/best_model.pdparams
LearningRate:
  base_lr: 0.00001
  schedulers:
  - !PiecewiseDecay
    gamma: 0.1
    milestones: [20, 25]
    use_warmup: false
  - !LinearWarmup
    start_factor: 0.001
    steps: 1000
```

Set a distinct output directory for each run. The training entry point accepts an explicit random seed via `EXPERIMENT_SEED`; the recorded repeated-run directory labels are 3407, 3408 and 3409. The command history confirms explicit settings for 3407 and 3408; the 3409 setting still requires confirmation. For example:

```bash
EXPERIMENT_SEED=3407 python tools/train.py -c configs/asoc/proposed.yml --eval
```

## Implementation

- **MCCGA:** `mccga.py` and `hybrid_encoder.py`.
- **MQOM:** `mask_rtdetr_transformer.py`.
- **MLF:** `focal_tversky_loss.py` and `detr_loss.py` (with the loss import in `__init__.py`).

Select only the corresponding group of files when reproducing single-component variants in a clean upstream checkout. Use the FTL coefficient only for variants containing MLF. Internal parameter names and computations are retained. The MCCGA implementation expects square feature maps, as produced by the training and evaluation resize pipeline.

## Acknowledgements

The implementation builds on [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection), Mask RT-DETR, and the cascaded group attention work in [EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT). Original source notices and the upstream license are retained.

> Review status: Python syntax and configuration equivalence have been checked statically. The exact upstream revision availability, GPU execution in a fresh checkout, and remaining seed/split details have not yet been independently verified.
