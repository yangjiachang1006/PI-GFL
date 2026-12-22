# PlasticFusion-VAD

Weakly supervised video anomaly detection with paired **CLIP and I3D features** on UCF-Crime and XD-Violence. This repository adapts [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) with temporal difference attention, graph updates and cross-modal fusion.

The model takes precomputed feature sequences. You supply the features, split lists and annotations. The repository includes code, two fictional CSV examples and the CLIP tokenizer vocabulary. It contains no videos, dataset records, extracted features or trained weights.

## Setup

Run all commands from the repository root. The reference environment uses Python 3.10, PyTorch 2.7.1 and torchvision 0.22.1. For GPU training, install a compatible CUDA build of the two PyTorch packages before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python src/ucf_train.py --help
python src/xd_train.py --help
```

On first model construction the CLIP loader downloads ViT-B/16 weights to `~/.cache/clip/ViT-B-16.pt`. For offline use, place the [ViT-B/16 checkpoint](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) there in advance. The loader checks the file hash. The tokenizer reads `src/clip/bpe_simple_vocab_16e6.txt.gz` locally.

## Prepare the inputs

Use matching temporal intervals for both streams. Store each sequence as a two-dimensional NumPy array, preferably float32. CLIP expects `[T, 512]` and I3D expects `[T, 1024]`. One time step represents 16 frames. Raw video feature extraction is outside this repository.

| Dataset | Training manifest | Evaluation manifest | Frame labels |
| --- | --- | --- | --- |
| UCF-Crime | `list/ucf_train.csv` | `list/ucf_test.csv` | `list/gt_ucf.npy` |
| XD-Violence | `list/xd_train.csv` | `list/xd_test.csv` | `list/gt.npy` |

Each CSV starts with `path_clip,path_I3D,label`. Paths are relative to the working directory or absolute on your machine. Use one row per training crop and one row per evaluation video. See the [UCF example](list/ucf.example.csv) and [XD example](list/xd.example.csv). The example paths are fictional.

If you already have these inputs, skip to [Training and evaluation](#training-and-evaluation). Otherwise, the following utilities build them locally. The scripts replace their output files when rerun.

### UCF-Crime

Place `Anomaly_Train.txt`, `Anomaly_Test.txt` and `Temporal_Anomaly_Annotation.txt` in `list/`. Each split line names a video as `Class/video.mp4`. Under both feature roots, keep the class subfolder. The generator expects CLIP crops `video__0.npy` through `video__9.npy` for training and crop 5 for evaluation. I3D can use matching names or one shared `video.npy` per video. Folders containing `Normal` map to the label `Normal`.

```bash
python list/make_list.py ucf train --clip-root data/ucf/clip --i3d-root data/ucf/i3d
python list/make_list.py ucf test --clip-root data/ucf/clip --i3d-root data/ucf/i3d
python list/make_gt.py ucf
```

### XD-Violence

Use separate training and test directories. Both streams follow the same relative folder structure. Filenames encode the class and crop, for example `Event_label_B2-G-0__0.npy`. The generator keeps all training crops and selects crop 0 for evaluation. `A` denotes normal video. Anomaly codes are `B1`, `B2`, `B4`, `B5`, `B6` and `G`. Place the binary interval file `annotations.txt` in `list/`.

```bash
python list/make_list.py xd train --clip-root data/xd/train/clip --i3d-root data/xd/train/i3d
python list/make_list.py xd test --clip-root data/xd/test/clip --i3d-root data/xd/test/i3d
python list/make_gt.py xd
```

Use `--test-crop` to change the evaluation crop. Regenerate frame labels whenever the test CSV changes. The converter reads `video class start end ...` for UCF and `video start end ...` for XD. It treats intervals as start-inclusive and end-exclusive, skips `-1 -1` placeholders and concatenates labels in CSV order. Each video contributes `16 × T` labels. The optional interactive tool `python data/compare.py` compares filenames in two folders.

## Training and evaluation

Run the pair for your dataset. Training creates `model/` and exports the selected state dictionary. Standalone evaluation requires that dictionary or a compatible one supplied with `--model-path`.

```bash
# UCF-Crime
python src/ucf_train.py
python src/ucf_test.py --model-path model/ucf.pth

# XD-Violence
python src/xd_train.py
python src/xd_test.py --model-path model/xd.pth
```

- Override defaults with `--train-list`, `--test-list`, `--gt-path`, `--batch-size` or `--max-epoch`. UCF draws one full batch each from normal and anomalous videos per step.
- The scripts report frame-level ROC AUC and average precision. Output 1 uses the anomaly classifier. Output 2 uses one minus the predicted probability of the normal prompt. Segment mAP utilities remain under `src/utils/` and are inactive by default.
- **Checkpoint selection uses the evaluation split during training.** UCF selects by AUC1 and XD by AP2. For a held-out benchmark, pass validation files to training via `--test-list` and `--gt-path`. Reserve the test files for the standalone evaluation command.
- Training checkpoints are `model/ucf_checkpoint.pth` and `model/xd_checkpoint.pth`. The `--use-checkpoint` flag restores model and optimizer state. The epoch loop and learning-rate schedule restart.

## Code guide

| File | Role |
| --- | --- |
| [src/model.py](src/model.py) | Temporal CLIP encoder, I3D projection, cross-attention and prompt scoring |
| [src/utils/layers.py](src/utils/layers.py) | Graph convolutions, plastic adjacency and fusion residuals |
| [src/utils/test_dataset.py](src/utils/test_dataset.py) | Paired features for both training and evaluation |
| [src/clip/](src/clip/) | CLIP encoder, tokenizer and vocabulary |
| [list/](list/) | Manifest generation, annotation conversion and CSV examples |

## Attribution and license

This project builds on Peng Wu, Xuerong Zhou, Guansong Pang, Yujia Sun, Qingsen Yan, Peng Wang and Yanning Zhang, *VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection*, AAAI 2024. Please cite the original paper when using this work.

The repository retains the [Apache 2.0 license](LICENSE). The [OpenAI CLIP](https://github.com/openai/CLIP) components and vocabulary carry the [MIT notice](src/clip/LICENSE). The original project also acknowledges [XDVioDet](https://github.com/Roc-Ng/XDVioDet) and [DeepMIL](https://github.com/Roc-Ng/DeepMIL).
