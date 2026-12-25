# Fine-Tuning an AI Model for Free on a Cloud GPU (Google Colab + Unsloth)

This guide walks through the end-to-end process of fine-tuning an open-source Large Language Model (**Llama 3.2 3B**) using a custom `.csv` dataset on a free cloud GPU in **Google Colab**—no local GPU hardware required.

---

## Step 1: Prepare & Fix Your CSV Dataset

Your training dataset needs two clear columns: `input` and `output`.

### Common CSV Formatting Fixes
If you are using the `x-data.csv` dataset from the original tutorial, watch out for two common formatting issues:
1. **Unescaped Double Quotes (Line 190):** Standard CSV parsers do not recognize backslashes (`\"`) inside quoted fields. Instead, double up the inner double quotes (`""`):
   - **Broken:** `"Remove the trailing comma after '30' and use double quotes for keys: '{ \"name\": \"John\", \"age\": 30 }'"`
   - **Fixed:** `"Remove the trailing comma after '30' and use double quotes for keys: '{ ""name"": ""John"", ""age"": 30 }'"`
2. **Leading Spaces After Commas (`", "`):** A space between a comma and an opening quote can confuse standard parsers into splitting text on commas inside sentences. (Our Python loader in Step 5 handles this automatically using `skipinitialspace=True`).

---

## Step 2: Enable the Free Cloud GPU in Google Colab

1. Open Google Colab and click **+ New notebook**.
2. In the top menu bar, click **Runtime** -> **Change runtime type**.
3. Under **Hardware accelerator**, select **T4 GPU** and click **Save**.
4. Click **Connect** in the top-right corner and confirm that **T4** appears next to your RAM/Disk meter.

---

## Step 3: Install Unsloth

Click the first code cell, paste the single-line command below, and press **Shift + Enter** (or click the **Play** button) to install **Unsloth**, which optimizes fine-tuning to run fast on a free T4 GPU:

```python
!pip install unsloth
```

*Wait about 1–2 minutes until the spinning circle turns into a green checkmark (`Successfully installed unsloth...`) before running the next step.*

---

## Step 4: Upload Your CSV Dataset to Colab

1. Click the **Folder icon** (**Files**) on the left sidebar of Google Colab.
2. Click the **Upload to session storage** icon (page with an upward arrow).
3. Select your `x-data.csv` file from your computer and wait for it to appear in the file list.

---

## Step 5: Load the Base Model & Format Your Dataset

Add a new code cell (**+ Code**), paste the script below, and run it. This downloads **Llama-3.2-3B-Instruct** in 4-bit precision, attaches LoRA adapters (so only ~1% of weights need to be trained), and cleanly parses your CSV file:

```python
from unsloth import FastLanguageModel
import pandas as pd
from datasets import Dataset
import torch

# 1. Load a free, open base model onto the cloud T4 GPU
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-3B-Instruct",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Add LoRA adapters for fast, memory-efficient fine-tuning
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
)

# 3. Cleanly load the CSV (handles spaces after commas & skips malformed lines)
df = pd.read_csv("x-data.csv", skipinitialspace=True, on_bad_lines="skip")
df.columns = df.columns.str.strip()  # Removes leading space from " output"
df = df.dropna()

dataset = Dataset.from_pandas(df)

def format_prompts(examples):
    texts = []
    for inp, out in zip(examples["input"], examples["output"]):
        text = f"### Instruction:\n{str(inp).strip()}\n\n### Response:\n{str(out).strip()}<|eot_id|>"
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(format_prompts, batched=True)
print(f"Successfully loaded {len(dataset)} training examples!")
```

---

## Step 6: Configure Hyperparameters & Train the Model

Add another code cell, paste the training configuration below, and click **Play** to start training the model's weights:

```python
from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4, # Effective batch size = 8
        num_train_epochs = 8,            # Number of full passes through the dataset
        learning_rate = 3e-4,            # 0.0003 learning rate
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 5,
        output_dir = "outputs",
    ),
)

# Start training and monitor the Training Loss
trainer.train()
```

### Key Hyperparameters Explained
| Parameter | Value Used | Purpose |
| :--- | :--- | :--- |
| `num_train_epochs` | `8` | How many times the model loops through your entire CSV dataset. |
| `per_device_train_batch_size` | `2` (Effective `8`) | Number of examples processed before updating model weights. |
| `learning_rate` | `3e-4` (`0.0003`) | Controls how aggressively the model adjusts weights after each step. |

As training runs, watch the **Training Loss** column in the output table—a steady decrease confirms that the model is learning from your dataset.

---

## Step 7: Test & Save Your Fine-Tuned Model

### 1. Run Inference to Test Responses
Add a new code cell to switch the model into fast inference mode and test it on a prompt:

```python
FastLanguageModel.for_inference(model)

prompt = "### Instruction:\nExplain the moral of the story 'The Tortoise and the Hare'.\n\n### Response:\n"
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 2. Save Your Trained LoRA Adapters
Because Google Colab resets temporary session storage when you disconnect, save your trained LoRA adapter weights locally (or mount Google Drive) before closing the tab:

```python
# Save LoRA adapter weights and tokenizer to a local folder
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")
```

To persist them permanently in Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')

model.save_pretrained("/content/drive/MyDrive/llama3_finetuned_lora")
tokenizer.save_pretrained("/content/drive/MyDrive/llama3_finetuned_lora")
```
