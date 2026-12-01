# C-APO: Conflict-Aware Direct Preference Optimization (ICLR '26)

This repository provides code for our paper "More Than What Was Chosen: LLM-based Explainable Recommendation Beyond Noisy User Preferences."

- **Supervised Fine-Tuning (SFT)** as the initial stage, and  
- **Conflict-Aware Preference Optimization (C-APO)** as a reinforcement learning–style objective for preference calibration.

We referred to the source code of Open-R1 (https://github.com/huggingface/open-r1).
The dataset is based on Amazon Reviews and has already been **publicly released**.

> ✅ This project assumes a **2×GPU** environment and uses **DeepSpeed ZeRO-2**.

---

## Project Structure

```
.
├── sft.sh              # Stage 1: Supervised Fine-Tuning
├── cadpo.sh            # Stage 2: CAPO Reinforcement Learning
├── src/
│   └── open_r1/
│       └── rationales/
│           └── amazon_dataset/
│               └── [Place the full dataset here]
```

---

## Quick Start

## Environment Setting
***
```bash
pip install -r requirements.txt
```


### 1. Download the Dataset

Please download the full Amazon rationale dataset (https://drive.google.com/drive/folders/1EGI8ZJ7ABjrKrniybddEA24PleR2V31M?usp=share_link) and place it under:

src/open_r1/rationales/amazon_dataset/

---

### 2. Hugging Face Access for Gemma

This project uses [`gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it) as the LLM backbone.

Make sure you:
- Have a [Hugging Face](https://huggingface.co/) account
- Accept the terms for Gemma model access
- Authenticate with your Hugging Face token:

```bash
huggingface-cli login
```

### 3. Stage 1: Supervised Fine-Tuning (SFT)

Run the following script to fine-tune the base LLM:

```bash
bash sft.sh
```

(1) Uses gemma-3-4b-it as the backbone
(2) Configured for DeepSpeed ZeRO-2 with 2 GPUs
(3) Ensure each GPU has at least 24GB memory


### 4. Stage 2: Conflict-Aware Preference Optimization (CAPO)

Once SFT is complete, run:

```bash
bash cadpo.sh
```

This will:
(1) Load the SFT-trained checkpoint
(2) Apply CAPO-style preference optimization
(3) Align the model with both revealed and rationalized preferences

Also configured for DeepSpeed ZeRO-2 and 2-GPU setup

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{park2026more,
  title={More Than What Was Chosen: LLM-based Explainable Recommendation Beyond Noisy User Preferences},
  author={Park, Chung and Yun, Hyeongjun and Kim, Taesan and Hong, Junui and Hong, Dongjoon and Myong, Mira and Oh, Jihoon and Cho, MinCheol and Park, Kijung and Choi, Min and others},
  booktitle={International Conference on Learning Representations},
  volume={2026},
  pages={24741--24764},
  year={2026}
}
```
