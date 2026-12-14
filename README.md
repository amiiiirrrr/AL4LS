# AL4LS · Active Learning for Laparoscopic Video Segmentation

AL4LS compares which surgical video frames to annotate for semantic segmentation with DeepLabV3+. It simulates an annotation workflow by training on a small labeled set, selecting frames from a pool, and using their existing masks in the next training round. The accompanying study examines how frame redundancy and class imbalance affect sampling on CholecSeg8k, Dresden, EndoVis 2018, and our dataset. [Accepted manuscript](https://biblio.ugent.be/publication/01KTX9RNX5EFE59SA021THCR8P)

## Installation

From the directory containing this README, create a Python 3 environment and enter the model directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
cd DeepLabV3Plus-Pytorch
```

Install matching PyTorch and TorchVision builds for your hardware, then install the Python dependencies below. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```bash
python -m pip install numpy pillow scikit-learn scipy tqdm matplotlib visdom
```

For the optional SSIM analysis and plotting scripts, also install `opencv-python`, `scikit-image`, `seaborn`, and `pandas`.

The training examples use ImageNet-initialized ResNet-50. Put `resnet50-19c8e357.pth` in `pretrained/` or pass its location with `--ckpt_imagenet`. For `--model deeplabv3plus_resnet18`, use `resnet18-5c106cde.pth`. The model constructors also look for these weights in the PyTorch cache and download them on a cache miss. [ResNet-50 weights](https://download.pytorch.org/models/resnet50-19c8e357.pth) · [ResNet-18 weights](https://download.pytorch.org/models/resnet18-5c106cde.pth)

## Dataset preparation

The checkout includes frame ID lists. Obtain the images and masks from the dataset releases and convert them with the scripts below. The converters use paths defined in the scripts. Set their source and output paths for your machine before running them. To use the supplied splits, convert into a separate directory first and copy the resulting `JPEGImages/` and `SegmentationClass/` folders into the layout below. Check that converted filenames match the split IDs.

| Dataset | `--dataset` | Classes, including background | Converter | Data source |
| --- | --- | ---: | --- | --- |
| CholecSeg8k | `cholec_seg8k` | 8 | [convert_to_voc2012.py](data_preprocessing/cholec_seg8k/convert_to_voc2012.py) | [Supervisely-format release](https://datasetninja.com/cholec-seg8k) |
| Dresden Surgical Anatomy Dataset | `dresden` | 12 | [convert_to_voc2007.py](data_preprocessing/dresden/convert_to_voc2007.py) | [Figshare dataset](https://doi.org/10.6084/m9.figshare.21702600) |
| Endoscapes | `endoscapes` | 7 | [conver2voc2007.py](data_preprocessing/endospace/conver2voc2007.py) | [Endoscapes release](https://github.com/CAMMA-public/Endoscapes) |
| EndoVis 2018 Robotic Scene Segmentation | `robotic` | 10 | [convert2voc2007.py](data_preprocessing/robotic_scene_seg_endovis2018/convert2voc2007.py) | [Challenge data page](https://endovissub2018-roboticscenesegmentation.grand-challenge.org/Data/) |

Set the CholecSeg8k input path to the `ds/` folder of the Supervisely export. It should contain `img/` and `ann/`, with `meta.json` next to `ds/`. The CholecSeg8k script writes a `VOC2007` directory. The trainers also accept our dataset with 14 classes. 

```text
DeepLabV3Plus-Pytorch/datasets/data/<dataset>/VOCdevkit/VOC2007/
├── JPEGImages/                # RGB frames as <frame_id>.png
├── SegmentationClass/         # Class-index masks as <frame_id>.png
└── ImageSets/Segmentation/
    ├── init.txt               # Initially labeled frames
    ├── cycles.txt             # Frames eligible for acquisition
    ├── val.txt                # Validation frames
    └── full_train.txt         # Required for the fully supervised baseline
```

Each split file contains one frame ID per line without the extension. Masks must store integer class IDs in a single channel or as palette indices. Use `255` for pixels ignored during training. Keep the default `datasets/data/` path for active learning because several sampling methods read images directly from that location.

## Run an experiment

Run the commands from `DeepLabV3Plus-Pytorch/`. Set `--gpu_id` to your CUDA device index. The examples set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for each training process because the saved checkpoints also contain a NumPy validation score, which the default PyTorch 2.6+ loader can reject. Use this setting only with checkpoints you generated or obtained from a trusted source. [PyTorch checkpoint loading](https://docs.pytorch.org/docs/stable/notes/serialization.html#torch-load-with-weights-only-true)

### Active learning

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python main.py \
  --dataset cholec_seg8k --sampling_method Random --gpu_id 0 \
  --model deeplabv3plus_resnet50 --ckpt_imagenet pretrained/resnet50-19c8e357.pth \
  --num_cycles 5 --num_epochs_per_cycle 100 --batch_size 8 --random_seed 42
```

The script trains on `init.txt` first. It then adds a batch of frames to the labeled set and retrains from the configured initialization at each cycle. The final cycle includes all remaining frames. Swap `Random` for any of the case-sensitive values below to compare sampling strategies.

| Strategy | `--sampling_method` values |
| --- | --- |
| Random baseline | `Random` |
| Predictive uncertainty | `Entropy`, `MCD` (Monte Carlo dropout), `BALD` |
| Feature diversity | `Coreset`, `Kmeans` |
| Diversity and uncertainty | `BADGE`, `KmeansMCD`, `CoresetMCD` |

### Fully supervised baseline

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python main_full_training.py \
  --dataset cholec_seg8k --gpu_id 0 \
  --model deeplabv3plus_resnet50 --ckpt_imagenet pretrained/resnet50-19c8e357.pth \
  --num_epochs_per_cycle 100 --batch_size 8 --random_seed 42
```

`full_train.txt` contains the combined `init.txt` and `cycles.txt` frame IDs. This file is supplied for `cholec_seg8k`, `dresden`, and `robotic`. For Endoscapes, create it before running the fully supervised baseline.

```bash
split_dir=datasets/data/endoscapes/VOCdevkit/VOC2007/ImageSets/Segmentation
awk 'NF' "$split_dir/init.txt" "$split_dir/cycles.txt" > "$split_dir/full_train.txt"
```

## Evaluation and outputs

- Active learning writes `log.txt` and the best checkpoint by validation mean intersection over union (mIoU) under `results/<dataset>/<method>/init/` and `cycle_<n>/`. It also writes cumulative `cycle<n>_<method>.txt` lists and the remaining `unlabeled_pool_<method>.txt` to both the method directory and the dataset split directory.
- Fully supervised training writes `log.txt` and the best checkpoint under `results_full_training/<dataset>/`.
- Both training scripts evaluate their best checkpoints and report mean and per-class IoU and accuracy. 

The standalone `test.py` and `predict.py` need adaptation for these datasets. `test.py` uses the older VOC loader signature, and `predict.py` hard-codes a nine-class model for VOC input.

## Repository layout

| Path | Contents |
| --- | --- |
| [DeepLabV3Plus-Pytorch/](DeepLabV3Plus-Pytorch/) | Training scripts, model definitions, sampling methods, dataset loaders, and metrics |
| [DeepLabV3Plus-Pytorch/datasets/data/](DeepLabV3Plus-Pytorch/datasets/data/) | Frame ID lists for the prepared datasets |
| [data_preprocessing/](data_preprocessing/) | Dataset converters, class counts, and structural similarity (SSIM) analysis |
| [plots.py](DeepLabV3Plus-Pytorch/plots.py) and [tsne_plot.py](DeepLabV3Plus-Pytorch/tsne_plot.py) | Experiment summaries and feature visualizations |

## Citation

If you use AL4LS in your research, cite the proceedings paper. [Springer publication](https://doi.org/10.1007/978-3-032-08009-7_24)

```bibtex
@inproceedings{mousavi2026balancing,
  author    = {Mousavi, Seyed Amir and Anzaku, Esla Timothy and Ozbulak, Utku
               and De Muynck, Robbe and Tozzi, Francesca and Rashidian, Nikdokht
               and Willaert, Wouter and De Neve, Wesley},
  title     = {Balancing Redundancy and Diversity: An In-Depth Analysis of
               Active Learning for Laparoscopic Video Segmentation},
  booktitle = {Data Engineering in Medical Imaging},
  series    = {Lecture Notes in Computer Science},
  volume    = {16191},
  pages     = {244--254},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-08009-7_24}
}
```

The segmentation implementation builds on Gongfan Fang's MIT-licensed DeepLabV3Plus-Pytorch. [Upstream repository](https://github.com/VainF/DeepLabV3Plus-Pytorch) · [Upstream license](https://github.com/VainF/DeepLabV3Plus-Pytorch/blob/master/LICENSE)
