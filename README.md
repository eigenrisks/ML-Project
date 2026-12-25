# ML-Project

A hands-on machine learning repository containing practical notebooks, datasets, and step-by-step guides for **LLM fine-tuning** and **Retrieval-Augmented Generation (RAG)** workflows—built to run on free cloud GPUs.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `mode_training_001.md` | Complete step-by-step guide for fine-tuning **Llama 3.2 3B** on a custom CSV dataset using **Unsloth** and a free **Google Colab T4 GPU**. |
| `RAG_YouTube_Tutorial.ipynb` | Jupyter/Colab notebook demonstrating a Retrieval-Augmented Generation (RAG) pipeline. |
| `LICENSE` | GNU General Public License v3.0 (GPL-3.0). |

---

## Featured Guide: Free Cloud LLM Fine-Tuning (`mode_training_001.md`)

### Overview
This workflow demonstrates how to customize open-weight Large Language Models without needing local GPU hardware:
- **Base Model:** `unsloth/Llama-3.2-3B-Instruct` (4-bit quantized)
- **Fine-Tuning Method:** LoRA (Low-Rank Adaptation) via **Unsloth** & Hugging Face `TRL`
- **Compute Environment:** Free NVIDIA T4 GPU on **Google Colab**
- **Dataset Format:** Two-column CSV (`input`, `output`) covering logic, coding, and planning tasks

### Quickstart
1. Open **Google Colab** and switch your runtime to **T4 GPU** (`Runtime` -> `Change runtime type` -> `T4 GPU`).
2. Follow the 6-step walkthrough in [`mode_training_001.md`](./mode_training_001.md) to:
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

## License
This project is licensed under the **GPL-3.0 License** — see the [`LICENSE`](./LICENSE) file for details.
