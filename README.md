# ML-Project

A hands-on machine learning repository containing practical notebooks, datasets, and step-by-step guides for **LLM fine-tuning** and **Retrieval-Augmented Generation (RAG)** workflows—built to run on free cloud GPUs.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `model_training_001.md` | Complete step-by-step guide for fine-tuning **Llama 3.2 3B** on a custom CSV dataset using **Unsloth** and a free **Google Colab T4 GPU**. |
| `RAG_YouTube_Tutorial.ipynb` | Jupyter/Colab notebook demonstrating a Retrieval-Augmented Generation (RAG) pipeline. |
| `LICENSE` | GNU General Public License v3.0 (GPL-3.0). |

---

## Featured Guide: Free Cloud LLM Fine-Tuning (`model_training_001.md`)

### Overview
This workflow demonstrates how to customize open-weight Large Language Models without needing local GPU hardware:
- **Base Model:** `unsloth/Llama-3.2-3B-Instruct` (4-bit quantized)
- **Fine-Tuning Method:** LoRA (Low-Rank Adaptation) via **Unsloth** & Hugging Face `TRL`
- **Compute Environment:** Free NVIDIA T4 GPU on **Google Colab**
- **Dataset Format:** Two-column CSV (`input`, `output`) covering logic, coding, and planning tasks

### Quickstart
1. Open **Google Colab** and switch your runtime to **T4 GPU** (`Runtime` -> `Change runtime type` -> `T4 GPU`).
2. Follow the 6-step walkthrough in [`model_training_001.md`](./model_training_001.md) to:
   - Clean and upload your `.csv` training dataset
   - Install `unsloth`
   - Load the 4-bit base model with LoRA adapters
   - Configure hyperparameters (`epochs = 8`, `learning_rate = 3e-4`, effective `batch_size = 8`) and monitor training loss

---

## Requirements
- A free Google account (for Google Colab T4 GPU access)
- Python 3.10+ (pre-configured in Colab)
- Key libraries: `unsloth`, `trl`, `transformers`, `datasets`, `pandas`, `torch`

---
## 🚀 Track B: 4-Bit QLoRA Fine-Tuning (`Model_training_Kaggle_001.ipynb`)

A complete, end-to-end Supervised Fine-Tuning (SFT) pipeline that fine-tunes **Qwen2.5-1.5B-Instruct** using **4-bit QLoRA** (`Unsloth` + Hugging Face `TRL` & `PEFT`) on a free NVIDIA T4 GPU in Kaggle.

### 📌 Overview & Architecture
* **Notebook File:** [`Model_training_Kaggle_001.ipynb`](./Model_training_Kaggle_001.ipynb)
* **Base Model:** [`unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`](https://huggingface.co) (1.54B parameters quantized to 4-bit `NF4`, ~1.14 GB)
* **Trainable Adapters (LoRA):** Rank `r=16`, `lora_alpha=16` attached across all 7 projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) in all 28 transformer blocks (**18,464,768 trainable parameters / 1.18% of model**)
* **Dataset:** [`trl-lib/Capybara`](https://huggingface.co) (600 multi-turn instruction conversations split 90/10 into 540 train and 60 validation rows, formatted with Qwen's ChatML template)
* **Hardware & Memory:** Runs on a single free **NVIDIA T4 (15 GB VRAM)** using `<6.5 GB` peak VRAM

---

### 🗂️ Notebook Walkthrough (Cells 1–7)
1. **Cell 1 — Environment & Auth:** Verifies `Tesla T4` GPU (`nvidia-smi`), installs `unsloth`, `trl`, `peft`, `bitsandbytes`, and `safetensors`, and authenticates with Hugging Face Hub via Kaggle Secrets (`HF_TOKEN`).
2. **Cell 2 — 4-Bit Model & LoRA Setup:** Loads the frozen 4-bit base model and attaches 196 pairs of trainable LoRA matrices (`lora_A` and `lora_B`).
3. **Cell 3 — Zero-Leakage Data Prep:** Splits train/validation sets *before* preprocessing and applies `tokenizer.apply_chat_template(...)`.
4. **Cell 4 — Baseline Inference:** Captures the untuned base model's response on a held-out prompt prior to training.
5. **Cell 5 — Training & Hub Checkpointing:** Trains for 90 steps (`batch_size=2`, `gradient_accumulation_steps=4`, `lr=2e-4`, cosine schedule) with validation evaluation and automatic Hugging Face Hub uploads every 30 steps.
6. **Cell 6 — Weight Inspection & Post-Training Eval:** Inspects `adapter_model.safetensors` to verify independent weight updates between **Layer 0** and **Layer 27**, then compares post-training output against the baseline.
7. **Cell 7 — Standalone Merge:** Bakes the LoRA adapter into the base weights ($W + \frac{\alpha}{r}BA$) and pushes a standalone 16-bit model (`merged_16bit`) to Hugging Face Hub.

---

### ⚙️ How to Reproduce on Kaggle
1. Import `Model_training_Kaggle_001.ipynb` into [Kaggle Notebooks](https://kaggle.com).
2. Under **Notebook Settings**, set **Accelerator** to `GPU T4 x2` and toggle **Internet** to `On`.
3. Under **Add-ons → Secrets**, add a secret named `HF_TOKEN` with a Hugging Face **Write** access token.
4. Run all cells sequentially (`Run All`).

---
## License
This project is licensed under the **GPL-3.0 License** — see the [`LICENSE`](./LICENSE) file for details.
