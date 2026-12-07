# Data-Efficient Optimization of SAM for Automatic Bubble Segmentation

Final project for the Reinforcement Learning course at National Taiwan University (Fall 2025). A Proximal Policy Optimization (PPO) agent learns to add and remove positive and negative point prompts for the Segment Anything Model (SAM-HQ) to segment pores in SEM images of foam materials.

📄 **Report:** [RL_final_project.pdf](RL_final_project.pdf)

## Team

This is a 4-person team project. The core training, inference, and evaluation code (`train_gpu.py`, `inference_gpu.py`, `utils_gpu.py`, `lora.py`, `utils_test.py`) was written by my teammates [@jamieisgood](https://github.com/jamieisgood), [@MayCheng521](https://github.com/MayCheng521), and [@hoshisorasama](https://github.com/hoshisorasama). My contributions: organizing and cleaning up the codebase for this release, writing `combine.py`, maintaining the setup files and documentation, and co-authoring the report.

This repository is a single-commit snapshot of our team's working repository.

## Acknowledgements

This work builds on **Plug-and-Play PPO** (Liu et al., *Plug-and-Play PPO: An Adaptive Point Prompt Optimizer Making SAM Greater*, CVPR 2025; [code](https://github.com/XueyuLiu/PPO)) and uses the [SAM-HQ](https://github.com/SysCV/sam-hq) segmentation model.

---

## 🔧 Install SAM-HQ Weights



This project requires the **SAM-HQ (Segment Anything High-Quality)** model.

Please download the official weight file from HuggingFace:

👉 **[https://huggingface.co/lkeab/hq-sam/blob/main/sam_hq_vit_l.pth](https://huggingface.co/lkeab/hq-sam/blob/main/sam_hq_vit_l.pth)**

After downloading, place the file at:

```
segmenter/checkpoint/sam_hq_vit_l.pth
```

Final directory structure:

```
segmenter/
    checkpoint/
        sam_hq_vit_l.pth
```

If the file is missing, training will raise:

```
FileNotFoundError: ./segmenter/checkpoint/sam_hq_vit_l.pth not found
```

---

## 🚀 Training on GPU

To start training with GPU acceleration, run:

```bash
python train_gpu.py
```

Make sure your environment has:

* PyTorch with CUDA
* stable-baselines3
* tqdm
* wandb (optional)
* scikit-learn
* PIL
* numpy

Example installation:

```bash
pip install -r requirements.txt
```

---

## 📁 Required Data Structure

The SEM dataset is not included in this repository. Ensure your folders follow this layout:

```
prompts/
    pore1_4on4/
        initial_prompts/
            <prefix>_features.pt
            <prefix>_initial_indices_pos.pt
            <prefix>_initial_indices_neg.pt

dataset/
    pore1_4on4/
        pore1_images/
            <prefix>.png
        pore1_masks/
            <prefix>.png
```

Each `<prefix>` must have:

* features
* pos indices
* neg indices
* raw image
* ground truth mask

