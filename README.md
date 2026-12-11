# CVCDC

**Cross-View Consistency Contrast and Dynamic Calibration for Few-Shot Class-Incremental Learning**

Official implementation of our dual-stream network for few-shot class-incremental learning (FSCIL). CVCDC improves FSCIL along three lines — a CNN–ViT dual-stream encoder, a cross-view consistency contrastive objective, and a training-free dynamic prototype calibration rule — and achieves 53.06% / 62.36% / 55.89% final-session accuracy on CIFAR-100, CUB-200 and miniImageNet.

<img src='imgs/architecture.png' width='900' height='476'>

*Overview of the proposed CVCDC framework.*

## Method

- **Dual-stream encoder** — CNN and ViT branches fused through an asymmetric cross-attention module (ViT features as queries, CNN features as keys/values); the transformer is trained from scratch. See `models/vit/`, `models/fusion.py`.
- **Cross-view consistency contrast** — on top of SAVC's virtual-class momentum contrastive framework, every view is contrasted against all other views of the same instance, counteracting the tendency of virtual-class discrimination to separate semantically equivalent views. See `augmentations/multiview.py`, `losses.py`.
- **Dynamic Prototype Calibration (DPC)** — a similarity-weighted calibration rule at the sub-prototype level for virtual-class classifiers that maintain `m` sub-prototypes per class; requires no additional training. See `models/savc/Network.py::soft_calibration`.

CVCDC builds on the virtual-class formulation of [SAVC](https://arxiv.org/abs/2304.00426) (CVPR 2023). The original SAVC code path is preserved so results remain comparable; all CVCDC-specific components are switched off by default in the training scripts.

## Installation

```bash
git clone https://github.com/huxueweidd/cvcdc-fscil.git
cd cvcdc-fscil
conda create -n cvcdc python=3.10
conda activate cvcdc
pip install -r requirements.txt
```

Verified with Python 3.10 / PyTorch 1.13.1 / torchvision 0.14.1 (CUDA 11.7).

> **PyTorch 2.x note:** `augmentations/auto_augment/functional_tensor.py` imports `BroadcastingList2` from `torch.jit.annotations`, which was removed in PyTorch 2.x. If you need 2.x, replace that import with `from typing import List` and change the three annotations to `List[int]`.

## Datasets

We follow the [CEC](https://github.com/icoz69/CEC-CVPR2021) / [FSCIL](https://github.com/xyutao/fscil) protocol. The class-split index files are already included under `data/index_list/`; you only need to download the images and place them under `data/` (the default `-dataroot`).

**CIFAR-100** — downloaded automatically by torchvision on first run (`download=True` in `dataloader/cifar100/cifar.py`). Official page: https://www.cs.toronto.edu/~kriz/cifar.html (Python version, 161 MB). No manual setup needed — it will appear under `data/cifar-100-python/` after the first training run.

**CUB-200-2011** — download "Images and annotations" (1.1 GB) from the official Caltech page https://www.vision.caltech.edu/datasets/cub_200_2011/ (hosted at https://data.caltech.edu/records/20098). Extract into `data/` so that the following structure exists:

```
data/
└── CUB_200_2011/
    ├── images/                    # 200 class folders with .jpg images
    ├── images.txt
    ├── train_test_split.txt
    └── image_class_labels.txt
```

```bash
cd data
tar -xvzf CUB_200_2011.tgz
```

**miniImageNet** — the FSCIL split used by CEC is distributed as a prepared archive. Download `miniimagenet.tar` from the CEC dataset folder https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN (shared with CUB-200), then extract into `data/`:

```
data/
└── miniimagenet/
    ├── images/                    # class folders with .jpg images
    └── split/
        ├── train.csv
        ├── val.csv
        └── test.csv
```

```bash
cd data
tar -xvf miniimagenet.tar
```

> Note: CIFAR-100 images overlap with ImageNet; avoid ImageNet-pretrained backbones for CUB-200 if this matters for your evaluation (see the CUB-200 official page for details).

After preparing the images, verify that `data/index_list/{cifar100,cub200,mini_imagenet}/session_*.txt` exists — these define the base session and the 5-shot incremental sessions.

## Training

Set your data root (`-dataroot`), then run. To enable the full CVCDC method, pass `-use_vit True`, `-use_multiview True` and `-use_soft True`.

```bash
# CIFAR-100
python train.py -project cvcdc -dataset cifar100 -base_mode 'ft_cos' -new_mode 'avg_cos' \
  -lr_base 0.1 -lr_new 0.001 -decay 0.0005 -epochs_base 600 -schedule Cosine -gpu 0 \
  -temperature 16 -moco_dim 32 -moco_k 8192 -mlp -moco_t 0.07 -moco_m 0.995 \
  -size_crops 32 18 -min_scale_crops 0.9 0.2 -max_scale_crops 1.0 0.7 \
  -num_crops 2 4 -alpha 0.2 -beta 0.8 -constrained_cropping -fantasy rotation2 \
  -use_vit True -use_multiview True -use_soft True

# CUB-200
python train.py -project cvcdc -dataset cub200 -base_mode 'ft_cos' -new_mode 'avg_cos' \
  -lr_base 0.002 -lr_new 0.000005 -decay 0.0005 -gamma 0.1 -epochs_base 120 \
  -schedule Milestone -milestones 60 80 100 -gpu 0 -temperature 16 \
  -moco_dim 128 -moco_k 8192 -mlp \
  -moco_t 0.07 -moco_m 0.995 -size_crops 224 96 -min_scale_crops 0.2 0.05 \
  -max_scale_crops 1.0 0.14 -num_crops 2 4 -alpha 0.2 -beta 0.8 \
  -constrained_cropping -fantasy rotation2 \
  -use_vit True -use_multiview True -use_soft True

# miniImageNet
python train.py -project cvcdc -dataset mini_imagenet -base_mode 'ft_cos' -new_mode 'avg_cos' \
  -lr_base 0.1 -lr_new 0.1 -decay 0.0005 -gamma 0.1 -epochs_base 80 \
  -schedule Milestone -milestones 40 70 100 -gpu 0 -temperature 16 \
  -moco_dim 128 -moco_k 8192 -mlp \
  -moco_t 0.07 -moco_m 0.995 -size_crops 84 50 -min_scale_crops 0.2 0.05 \
  -max_scale_crops 1.0 0.14 -num_crops 2 4 -alpha 0.2 -beta 0.8 \
  -constrained_cropping -fantasy rot_color_perm12 \
  -use_vit True -use_multiview True -use_soft True
```

Each training command above is self-contained — copy and adapt it for your own runs.

## Code structure

- `train.py` / `test.py` — training and evaluation entry points
- `models/` — ResNet/ViT backbones, asymmetric fusion module and the CVCDC trainer/network
- `dataloader/` — dataset loaders and class-incremental samplers
- `augmentations/` — virtual-class fantasy, multi-view, constrained cropping and auto-augment
- `losses.py` — supervised contrastive loss
- `data/index_list/` — standard FSCIL class-split indices from CEC
- `imgs/` — figures from the paper
- `calibration_gain_analysis.py`, `efficiency_stats.py`, `measure_memory.py`, `plot_*.py` — analysis toolkit

## Citation

If you use CVCDC, please cite our paper:

```bibtex
@article{hu2026cvcdc,
  title={A Dual-Stream Network Based on Cross-View Consistency Contrast and Dynamic Calibration for Few-Shot Class-Incremental Learning},
  author={Hu, Xuewei and Li, Chen and Tian, Lihua and Zan, Xin and Wang, Zhendong},
  journal={Journal Name},
  year={2026}
}
```

If you use the base SAVC method, please also cite:

```bibtex
@inproceedings{song2023learning,
  title={Learning with Fantasy: Semantic-Aware Virtual Contrastive Constraint for Few-Shot Class-Incremental Learning},
  author={Song, Zeyin and Zhao, Yifan and Shi, Yujun and Peng, Peixi and Yuan, Li and Tian, Yonghong},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={24183--24192},
  year={2023}
}
```

## Acknowledgements

CVCDC builds on [SAVC](https://github.com/Zeyin-Song/SAVC) and [CEC](https://github.com/icoz69/CEC-CVPR2021). We thank the original authors.

## License

Released under the MIT License (see `LICENSE`). The original SAVC paper and code remain the property of their authors; please retain the SAVC citation when using the base method.
