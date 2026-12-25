# Complete Practical Guide to LLM Fine-Tuning with QLoRA on Kaggle

A self-contained, end-to-end manual covering everything from core AI training concepts (4-bit quantization, LoRA adapters, weight merging, `.safetensors` storage) to a complete 7-step runnable Kaggle workflow (`Qwen2.5-1.5B-Instruct` + `Unsloth` + `TRL`).

---

## Table of Contents
1. [Core Concepts: How LLM Training Actually Works](#1-core-concepts-how-llm-training-actually-works)
2. [Deep Dive: 4-Bit Quantization, LoRA Adapters & Weight Merging](#2-deep-dive-4-bit-quantization-lora-adapters--weight-merging)
3. [How AI Models & Weights Are Stored on Disk](#3-how-ai-models--weights-are-stored-on-disk)
4. [Part 1: One-Time Account & Secret Setup (Kaggle + Hugging Face)](#4-part-1-one-time-account--secret-setup-kaggle--hugging-face)
5. [Part 2: Kaggle Notebook Configuration](#5-part-2-kaggle-notebook-configuration)
6. [Part 3: Complete Step-by-Step Runnable Code (Cells 1 to 7)](#6-part-3-complete-step-by-step-runnable-code-cells-1-to-7)
7. [Part 4: Reading Logs, Warnings & Troubleshooting Free GPUs](#7-part-4-reading-logs-warnings--troubleshooting-free-gpus)
8. [Part 5: Basic-to-Expert Progression Roadmap](#8-part-5-basic-to-expert-progression-roadmap)

---

## 1. Core Concepts: How LLM Training Actually Works

### End-to-End Lifecycle
1. **Pretraining:** Teaching a blank neural network to predict the next token across trillions of web, book, and code words so it learns grammar, facts, and reasoning. This produces a **Base Model**.
2. **Supervised Fine-Tuning (SFT):** Showing the base model curated `(user_prompt, ideal_assistant_reply)` pairs so it learns to follow instructions and format answers properly instead of just autocompleting text.
3. **LoRA / QLoRA:** Freezing the original model weights and training tiny add-on adapter matrices (<2% of parameters). QLoRA compresses the frozen base model to 4-bit first so large models fit on free 15 GB GPUs.
4. **Preference Alignment (DPO / GRPO):** Refining tone, safety, and reasoning by showing pairs of `(chosen_answer, rejected_answer)` (Direct Preference Optimization) or scoring outputs with a reward function (GRPO).
5. **Evaluation:** Measuring accuracy on a held-out test set that the model never saw during training—never trusting training loss alone.
6. **Quantization & Deployment:** Merging adapters and exporting weights into fast inference formats (`safetensors` for `vLLM`, or `GGUF` for local laptop execution via `llama.cpp` / Ollama).

### Under the Hood: What Happens During One Training Step?
1. **Forward Pass:** A batch of formatted conversations is converted into token IDs and passed through all layers of the model to predict the next token at every position.
2. **Loss Calculation:** The model compares its predicted token probabilities against the actual answer tokens in your dataset. The mistake score is called **Loss** (lower = better predictions).
3. **Backward Pass (Backpropagation):** PyTorch calculates how much each trainable weight contributed to the error (gradients).
4. **Optimizer Step (`AdamW`):** The optimizer nudges the trainable weights slightly in the direction that reduces the loss.
5. **Gradient Accumulation:** When GPU memory only fits `batch_size=2`, accumulating gradients over `4` steps before updating weights mathematically simulates `batch_size=8` without extra VRAM.

---

## 2. Deep Dive: 4-Bit Quantization, LoRA Adapters & Weight Merging

### Analogy: The Printed Textbook & Transparent Sticky Notes
Think of the base LLM as a **giant printed textbook** and a LoRA adapter as a **pack of transparent sticky notes** placed over the pages to record new rules without altering the printed ink underneath.

### Step A: What Is the Base Model & 4-Bit Quantization?
* **Original Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (released by Alibaba Cloud). It contains **1.54 billion parameters** stored as 16-bit floating-point numbers (`bfloat16`, 2 bytes each), taking **~3.09 GB** on disk and in VRAM.
* **Who Converts It to 4-Bit?** Quantization libraries like `bitsandbytes` (or pre-quantized repos like `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`) compress each weight from **16 bits (2 bytes)** down to **4 bits (0.5 bytes)** using NormalFloat4 (`NF4`) lookup tables.
* **4-Bit Base Model Size:** Shrinks from **~3.09 GB** down to **~1.14 GB** (~70% smaller) while preserving ~99% of the model's reasoning ability.
* **Crucial Distinction:** Quantization shrinks and locks the base model first; **LoRA** is attached afterward. Combining 4-bit base weights + 16-bit LoRA adapters is called **QLoRA**.

### Step B: What Is LoRA & What Is a LoRA Adapter?
Inside a neural network, knowledge lives in massive 2D grids of decimal numbers called **weight matrices ($W$)**. For example, a single matrix in `Qwen2.5-1.5B` is a `1536 × 1536` grid containing **2,359,296 numbers**. A 28-layer model contains hundreds of these grids.

* **Why Full Fine-Tuning Is Hard:** Updating all 1.54 billion numbers requires storing gradients and 32-bit optimizer states for every single number—demanding 24–32+ GB of GPU VRAM.
* **How LoRA Solves It:** LoRA locks the giant square grid ($W$) in read-only mode and attaches a matched pair of skinny rectangular strips next to it:
  * **Strip A (`lora_A`):** `1536 × 16` (**24,576 numbers**) — initialized with random numbers at Step 0.
  * **Strip B (`lora_B`):** `16 × 1536` (**24,576 numbers**) — initialized with **all zeros (`0.0`)** at Step 0 so the adapter starts with zero distortion to the base model.
* **Why Both Strip A and Strip B Are Needed:** Multiplying a `1536 × 16` matrix (**B**) by a `16 × 1536` matrix (**A**) produces a full `1536 × 1536` update grid that covers every cell of the frozen matrix—while only training $24,576 + 24,576 = 49,152$ numbers (48x fewer parameters!).
* **Are Strip A and Strip B Identical Across Layers?** **No.** Every targeted matrix across all 28 layers (28 layers × 7 matrices = **196 pairs**) gets its own independent Strip A and Strip B. Bottom layers (Layer 0) learn low-level syntax/formatting, while top layers (Layer 27) learn high-level word choices.
* **What Is the "LoRA Adapter"?** The saved collection of all 196 pairs of Strip A and Strip B (~18.46M parameters total, or **1.18%** of the model).

### Step C: What Does Rank (`r=16`) Mean & How Does File Size Scale?
The parameter **`r` (Rank)** controls the width of Strip A and Strip B:
* **`r = 8` (Thin sticky note):** Trains fastest, uses least memory, prevents overfitting on small datasets; ideal for tone, style, or strict JSON formatting.
* **`r = 16` (Standard sweet spot):** Balances capacity and generalization for domain instructions and multi-step Q&A.
* **`r = 32` or `64` (Thick notepad):** Captures denser domain knowledge when training on thousands of complex examples.

**Adapter File Size Is Not Fixed (35–75 MB is typical for 1.5B–3B models at `r=16`):**

| Base Model Size | Rank (`r`) | Target Matrices | Approximate Adapter File Size |
| :--- | :--- | :--- | :--- |
| 1.5B (`Qwen2.5-1.5B`) | `r=8` | All 7 (`q,k,v,o,gate,up,down`) | ~18 MB |
| 1.5B (`Qwen2.5-1.5B`) | `r=16` | All 7 (`q,k,v,o,gate,up,down`) | ~37 MB |
| 1.5B (`Qwen2.5-1.5B`) | `r=32` | All 7 (`q,k,v,o,gate,up,down`) | ~74 MB |
| 8B (`Llama-3 / Qwen`) | `r=16` | All 7 (`q,k,v,o,gate,up,down`) | ~85–170 MB |
| 70B (`Llama-3 / Qwen`) | `r=16` | All 7 (`q,k,v,o,gate,up,down`) | ~400–800 MB |

### Step D: How Merging Creates a Standalone Model
During training, data flows through the frozen base matrix ($W$) and the adapter strips ($B 	imes A$) in parallel:
$$	ext{Output} = (W 	imes x) + \left(rac{lpha}{r} \cdot B 	imes A 	imes xight)$$

When you run `model.save_pretrained_merged(...)` or `model.push_to_hub_merged(...)`:
1. The base 4-bit model is dequantized back to 16-bit (`float16` / `bfloat16`).
2. For each of the 196 matrices, PyTorch multiplies Strip B by Strip A, scales by $rac{lpha}{r}$, and adds the result cell-by-cell into the base matrix:
   $$W_{	ext{new}} = W + \left(rac{lpha}{r} \cdot B 	imes Aight)$$
3. The separate LoRA strips are discarded, producing a **single standalone model** (~3.1 GB) with zero extra runtime overhead that loads directly in `transformers`, `vLLM`, or `llama.cpp`.

---

## 3. How AI Models & Weights Are Stored on Disk

When you save a model or adapter folder, it contains three core file types:

| File Name | What It Contains | Format |
| :--- | :--- | :--- |
| `model.safetensors` or `adapter_model.safetensors` | **The Weights:** Billions (or millions) of decimal numbers mapped to exact layer names (e.g., `model.layers.0.self_attn.q_proj.weight`). | **Safetensors** (fast, memory-mapped binary tensor format that prevents arbitrary code execution). |
| `config.json` or `adapter_config.json` | **The Blueprint:** Model dimensions (28 layers, hidden size 1536, vocab size 151,936, or LoRA `r=16`). Tells PyTorch how to build the empty skeleton before loading weights. | Plain JSON |
| `tokenizer.json` & `tokenizer_config.json` | **The Dictionary:** Maps subwords to integer token IDs (e.g., `"hello"` $ightarrow$ `15339`) and defines ChatML special tokens (`<|im_start|>`, `<|im_end|>`). | Plain JSON |

*(For running locally on laptops/CPUs via `llama.cpp` or Ollama, these files are converted into a single **`.gguf`** file that bundles weights, config, and tokenizer into one binary archive.)*

---

## 4. Part 1: One-Time Account & Secret Setup (Kaggle + Hugging Face)

1. **Verify Kaggle Phone Number (Mandatory for Free GPUs):**
   * Sign in to Kaggle $ightarrow$ click your profile avatar (top right) $ightarrow$ **Settings** $ightarrow$ **Phone Verification**.
   * Verify your mobile number via SMS to unlock **30 hours/week** of free GPU quota (resets every Saturday).
2. **Create a Hugging Face Write Token (Saves Checkpoints Permanently):**
   * Sign in to Hugging Face $ightarrow$ click your profile avatar $ightarrow$ **Settings** $ightarrow$ **Access Tokens** $ightarrow$ **Create new token**.
   * Choose **Write** access, name it `kaggle-training`, copy the `hf_...` token, and note your Hugging Face username.

---

## 5. Part 2: Kaggle Notebook Configuration

1. Open Kaggle $ightarrow$ **Code** $ightarrow$ **+ New Notebook**.
2. Open the right-hand **Notebook Options** sidebar (`|<` icon at top right):
   * **Accelerator:** Select **GPU T4 x2** (if grayed out, stop any active CPU session using the top-right power icon `⏻` and refresh the page after phone verification).
   * **Internet:** Toggle **On**.
3. Add your Hugging Face token:
   * Top menu bar $ightarrow$ **Add-ons** $ightarrow$ **Secrets** $ightarrow$ **Add Secret**.
   * **Label:** `HF_TOKEN`
   * **Value:** Paste your `hf_...` token $ightarrow$ **Save** $ightarrow$ ensure the checkbox next to `HF_TOKEN` is ticked.

---

## 6. Part 3: Complete Step-by-Step Runnable Code (Cells 1 to 7)

Create **7 separate code cells** in your Kaggle notebook and execute them sequentially (`Shift + Enter`).

### Cell 1: Verify GPU Hardware, Install Libraries & Authenticate
Checks that `Tesla T4` is active, installs Unsloth + Hugging Face libraries, and logs into your Hugging Face account automatically.

```python
# 1. Verify NVIDIA T4 GPU availability
!nvidia-smi

# 2. Install Unsloth and Hugging Face fine-tuning libraries (~2 minutes)
%%capture
!pip install -q --upgrade unsloth trl peft accelerate bitsandbytes datasets huggingface_hub safetensors

# 3. Authenticate with Hugging Face Hub using your Kaggle Secret
from kaggle_secrets import UserSecretsClient
from huggingface_hub import login, HfApi

hf_token = UserSecretsClient().get_secret("HF_TOKEN")
login(token=hf_token)

HF_USERNAME = HfApi().whoami()["name"]
print(f"Success! Logged in to Hugging Face as: {HF_USERNAME}")
```

### Cell 2: Load 4-Bit Base Model & Attach LoRA Adapters
Loads the pre-quantized 4-bit `Qwen2.5-1.5B-Instruct` model (~1.14 GB) and attaches trainable LoRA matrices (`r=16`, ~18.46M parameters = `1.18%`) to all 7 projection layers across all 28 transformer blocks.

```python
import torch
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 1024

# 1. Load frozen 4-bit base model + tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,          # Auto-selects float16 on T4 GPUs
    load_in_4bit=True,   # Compresses base weights to 4-bit NF4
)

# 2. Attach trainable LoRA adapters (Strip A + Strip B) to all 7 projection matrices
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,      # 0 enables Unsloth's fast CUDA kernels
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",  # Cuts activation VRAM by ~50%
    random_state=42,
)

model.print_trainable_parameters()
```

### Cell 3: Load, Split & Format Dataset (Preventing Data Leakage)
Loads 600 multi-turn Q&A conversations from `trl-lib/Capybara`, splits off 10% (60 rows) for validation **before** formatting, and applies Qwen's ChatML template (`<|im_start|>`, `<|im_end|>`).

```python
from datasets import load_dataset

# 1. Split into 540 train / 60 validation BEFORE processing
raw_split = load_dataset("trl-lib/Capybara", split="train[:600]").train_test_split(
    test_size=0.1,
    seed=42,
)

# 2. Format each conversation using Qwen2.5's exact chat template
def format_conversations(batch):
    formatted_texts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        for messages in batch["messages"]
    ]
    return {"text": formatted_texts}

train_ds = raw_split["train"].map(
    format_conversations, batched=True, remove_columns=raw_split["train"].column_names
)
eval_ds = raw_split["test"].map(
    format_conversations, batched=True, remove_columns=raw_split["test"].column_names
)

print(f"Training examples: {len(train_ds)} | Validation examples: {len(eval_ds)}")
print("
--- SAMPLE FORMATTED CONVERSATION (FIRST 600 CHARS) ---")
print(train_ds[0]["text"][:600])
```

### Cell 4: Baseline Inference Test (Before Fine-Tuning)
Generates a reply from the untuned base model so you can compare it directly against your fine-tuned model in Cell 6.

```python
FastLanguageModel.for_inference(model)

test_prompt = [
    {"role": "user", "content": "Explain gradient accumulation in 3 concise bullet points."}
]

prompt_ids = tokenizer.apply_chat_template(
    test_prompt,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to("cuda")

with torch.no_grad():
    baseline_output = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=160,
        temperature=0.3,
        do_sample=True,
    )

baseline_reply = tokenizer.decode(
    baseline_output[0][prompt_ids.shape[1]:], skip_special_tokens=True
)
print("--- BASELINE REPLY (BEFORE TRAINING) ---
")
print(baseline_reply)
```

### Cell 5: Train LoRA Adapter & Push Checkpoints to Hugging Face Hub
Trains for 90 steps (~3–4 minutes on T4) with effective batch size 8 (`2 × 4`), logs validation loss every 30 steps, and backs up adapter checkpoints automatically to your private Hugging Face repo.

```python
from trl import SFTTrainer, SFTConfig

HUB_ADAPTER_REPO = f"{HF_USERNAME}/qwen2.5-1.5b-qlora-starter"

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    args=SFTConfig(
        output_dir="./qwen-qlora-outputs",
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,

        # Memory & batching
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,     # Effective batch size = 8
        optim="paged_adamw_8bit",
        fp16=True,

        # Learning rate & schedule
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_steps=90,

        # Evaluation & Hub checkpoint persistence
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=30,
        save_strategy="steps",
        save_steps=30,
        push_to_hub=True,
        hub_model_id=HUB_ADAPTER_REPO,
        hub_private_repo=True,
        report_to="none",
    ),
)

trainer_stats = trainer.train()
trainer.push_to_hub()

print(f"
Training complete! Peak VRAM used: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
print(f"Adapter saved at: https://huggingface.co/{HUB_ADAPTER_REPO}")
```

### Cell 6: Inspect Layer 0 vs. Layer 27 Weights & Compare Inference
Opens `adapter_model.safetensors` to verify that Layer 0 (bottom) and Layer 27 (top) learned completely different non-zero numbers, then tests the fine-tuned model on the Cell 4 prompt.

```python
from safetensors.torch import load_file

# 1. Load saved adapter weights
weights = load_file("./qwen-qlora-outputs/adapter_model.safetensors")
print(f"Total LoRA matrices in adapter file: {len(weights)}")

# 2. Extract Strip A and Strip B from Layer 0 vs Layer 27 (q_proj)
l0_A = weights["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
l0_B = weights["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]

l27_A = weights["base_model.model.model.layers.27.self_attn.q_proj.lora_A.weight"]
l27_B = weights["base_model.model.model.layers.27.self_attn.q_proj.lora_B.weight"]

for label, tensor in [
    ("Layer 0 Strip A", l0_A),
    ("Layer 0 Strip B (started as all zeros)", l0_B),
    ("Layer 27 Strip A", l27_A),
    ("Layer 27 Strip B (started as all zeros)", l27_B),
]:
    print(f"
--- {label} ---")
    print(f"Shape: {tuple(tensor.shape)} | Mean: {tensor.mean():.6f} | Std: {tensor.std():.6f}")
    print(f"Sample numbers: {tensor.flatten()[:5].tolist()}")

print("
Are Layer 0 and Layer 27 Strip B identical?", torch.equal(l0_B, l27_B))

# 3. Run post-training inference on the exact same prompt
FastLanguageModel.for_inference(model)
with torch.no_grad():
    trained_output = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=160,
        temperature=0.3,
        do_sample=True,
    )

trained_reply = tokenizer.decode(
    trained_output[0][prompt_ids.shape[1]:], skip_special_tokens=True
)
print("
--- AFTER TRAINING REPLY ---
")
print(trained_reply)
```

### Cell 7: Merge LoRA into a Standalone 16-Bit Model & Push to Hub
Bakes the LoRA adapter permanently into the base model ($W + rac{lpha}{r}BA$) and uploads a standalone `model.safetensors` (~3.1 GB) repository that runs anywhere without `peft` or `unsloth`.

```python
HUB_MERGED_REPO = f"{HF_USERNAME}/qwen2.5-1.5b-merged-standalone"

model.push_to_hub_merged(
    HUB_MERGED_REPO,
    tokenizer,
    save_method="merged_16bit",
    token=hf_token,
    private=True,
)

print(f"Standalone merged model uploaded to: https://huggingface.co/{HUB_MERGED_REPO}")
```

---

## 7. Part 4: Reading Logs, Warnings & Troubleshooting Free GPUs

### Normal Status Messages vs. Real Errors
* **Red progress bars in Unsloth:** Normal—Unsloth prints fast-download bars in red (`ignore downloading bars which are red colored!`).
* **`FutureWarning: HF_HUB_ENABLE_HF_TRANSFER is deprecated`:** Harmless notice from `huggingface_hub`; ignore it.
* **`trainable params: 18,464,768 || all params: 1,562,179,072 || trainable%: 1.1820`:** Confirms Cell 2 succeeded.

### How to Read Training & Validation Loss
* **Healthy training:** Both `Training Loss` and `Validation Loss` decrease steadily across steps 30, 60, and 90.
* **Overfitting (Memorization):** `Training Loss` keeps dropping while `Validation Loss` starts rising. Fix by lowering `learning_rate` (e.g., `1e-4`), reducing `max_steps`, or adding more diverse training rows.

### Fixing `CUDA OutOfMemoryError` on 15 GB T4 GPUs
1. Set `per_device_train_batch_size=1` and `gradient_accumulation_steps=8` (keeps effective batch size at 8 while slashing activation memory).
2. Keep `use_gradient_checkpointing="unsloth"` enabled.
3. Reduce `MAX_SEQ_LEN` from `1024` to `512` (attention VRAM grows quadratically with sequence length).
4. Clear fragmented VRAM between failed runs:
   ```python
   import gc, torch
   gc.collect()
   torch.cuda.empty_cache()
   ```

---

## 8. Part 5: Basic-to-Expert Progression Roadmap

| Phase | Focus Area | Key Tools | Concrete Milestone ("Done" Criteria) |
| :--- | :--- | :--- | :--- |
| **Phase 1: Foundations** | PyTorch training loops, loss curves, mixed precision (`fp16`), vision & text baselines | `torch`, `timm`, `transformers` | Fine-tune `convnext_tiny` on an image dataset and `DistilBERT` on text; plot train vs. validation loss. |
| **Phase 2: PEFT & Custom Data** | QLoRA (`SFTTrainer`), chat templates, dataset cleaning & deduplication | `unsloth`, `peft`, `trl`, `datasets` | Fine-tune `Qwen2.5-1.5B/3B` on a custom task (e.g., strict JSON extraction) with >98% valid schema rate on unseen test rows. |
| **Phase 3: Alignment & Evals** | Direct Preference Optimization (`DPOTrainer`), synthetic data generation, RAG vs. fine-tuning | `trl`, `pydantic`, `chromadb` | Train a DPO adapter on `(chosen, rejected)` pairs and benchmark RAG vs. fine-tuned models on an automated eval set. |
| **Phase 4: Scale & Serving** | GGUF / AWQ quantization, high-throughput serving (`vLLM`), multi-GPU (`DDP` / `FSDP`) | `llama.cpp`, `vllm`, `accelerate`, `wandb` | Serve your merged model via `vLLM` at >40 tokens/sec and run multi-GPU training with automated checkpoint resumption. |
