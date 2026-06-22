<h1 align="center">Revisiting Geometric Obfuscation with Dual Convergent Lines for Privacy-Preserving Image Queries in Visual Localization</h1>

<div align="center">
  Jeonggon Kim · Heejoon Moon · Je Hyeong Hong
</div>

<p align="center">
  <b>Spatial AI Lab @ Hanyang University</b><br>
  CVPR 2026
</p>

[Paper](https://arxiv.org/abs/2604.22310) | [Preprocessed data](https://drive.google.com/drive/folders/1VTh58J47J7FtGzG4bXoflsty_oVY3o8E) | [Ray-cloud](https://github.com/PHANTOM0122/Ray-cloud) | [hloc](https://github.com/cvg/Hierarchical-Localization)

---

This repository is the official implementation of **"Revisiting Geometric Obfuscation with Dual Convergent Lines for Privacy-Preserving Image Queries in Visual Localization"**.

## 🚀 Introduction

We propose **Dual Convergent Lines (DCL)**, a novel keypoint obfuscation method designed for Privacy-Preserving Image Queries (PPIQ) in cloud-based visual localization. By strategically placing two fixed anchors on a central partition line and lifting each keypoint to a line originating from one of them, our approach makes geometry-recovery attacks fundamentally ill-posed. DCL demonstrates strong resilience against recent privacy attacks while maintaining practical localization performance and scalability.


This repository was initially developed from the [Ray-cloud](https://github.com/PHANTOM0122/Ray-cloud?utm_source=chatgpt.com) codebase and was subsequently extended to use the [Hierarchical Localization (hloc)](https://github.com/cvg/Hierarchical-Localization) pipeline. The provided datasets contain precomputed hloc outputs, including SfM models, local features, feature matches, and image-retrieval pairs.

## Installation

Clone the repository and initialize the environment:

```bash
git clone --recursive https://github.com/SpatialAILab/DCL-privacy-preserving-visual-localization.git
cd DCL-privacy-preserving-visual-localization
bash start.sh
```

`start.sh` installs the required dependencies and builds the customized PoseLib included in this repository.

## [PoseLib](https://github.com/PoseLib/PoseLib) Modification

The bundled PoseLib is modified to support the DCL pose solver. In particular, the following Python interface is added:

```python
poselib.estimate_l6p_two_anchors(...)
```

The main modifications for this solver are located in:

```text
PoseLib/PoseLib/robust.h
PoseLib/PoseLib/robust.cc
PoseLib/PoseLib/robust/ransac.h
PoseLib/PoseLib/robust/ransac.cc
PoseLib/pybind/pyposelib.cpp
```

The function is built and installed automatically by `bash start.sh`.

## Dataset

Download the preprocessed datasets from Google Drive:

- [Preprocessed hloc datasets](https://drive.google.com/drive/folders/1VTh58J47J7FtGzG4bXoflsty_oVY3o8E)

The shared folder contains the following dataset directories:

```text
7scenes/
aachen/
cambridge/
```

Set `DATASET_MOUNT` in `static/variable.py` to the directory containing these three folders:

```python
DATASET_MOUNT = "/absolute/path/to/DATASET_MOUNT"
```

For example, if the datasets are stored as follows:

```text
/home/user/dcl_data/
├── 7scenes/
├── aachen/
└── cambridge/
```

set:

```python
DATASET_MOUNT = "/home/user/dcl_data"
```

### Expected hloc Outputs

The code directly reads the precomputed hloc outputs using the following structure and file names.

#### 7-Scenes

```text
DATASET_MOUNT/
└── 7scenes/
    ├── 7scenes_densevlad_retrieval_top_10/
    │   ├── chess_top10.txt
    │   ├── fire_top10.txt
    │   ├── heads_top10.txt
    │   ├── office_top10.txt
    │   ├── pumpkin_top10.txt
    │   ├── redkitchen_top10.txt
    │   └── stairs_top10.txt
    └── <scene>/
        ├── sfm_superpoint+NN/
        ├── feats-superpoint-n4096-r1024.h5
        ├── feats-superpoint-n4096-r1024_matches-NN-mutual-dist.7_<scene>_top10.h5
        └── query_list_with_intrinsics.txt
```

Supported scenes are:

```text
chess, fire, heads, office, pumpkin, redkitchen, stairs
```

## Running Localization

After installing the dependencies and setting `DATASET_MOUNT`, run:

```bash
python main.py
```

By default, this runs localization on all 7-Scenes datasets specified by `SEVEN_DATASET` in `static/variable.py`.

To run a specific dataset, pass a Python-style list to `--dataset`:

```bash
# 7-Scenes
python main.py --dataset "['chess']"

# Cambridge Landmarks
python main.py --dataset "['KingsCollege']"

# Aachen Day-Night
python main.py --dataset "['aachen']"
```

### InvSfM setup

This step is required only for image-reconstruction experiments using InvSfM; it is not required for localization alone.

The original [InvSfM](https://github.com/francescopittaluga/invsfm) implementation by Pittaluga et al. was written in TensorFlow v1. For ease of use, Chanhyuk Yun reimplemented the pipeline in PyTorch as [invSfM_torch](https://github.com/ChanhyukYun/invSfM_torch).

Download the pretrained weights from the original [InvSfM repository](https://github.com/francescopittaluga/invsfm) and place the `wts` directory at:

```text
utils/invsfm/wts/
```

## 🎓 Citation

If you find our work useful for your research, please consider citing:

```bibtex
@inproceedings{kim2026revisiting,
  title={Revisiting Geometric Obfuscation with Dual Convergent Lines for Privacy-Preserving Image Queries in Visual Localization},
  author={Kim, Jeonggon and Moon, Heejoon and Hong, Je Hyeong},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}