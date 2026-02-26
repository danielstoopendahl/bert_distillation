import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
from torch.optim import AdamW
from tqdm import tqdm

# ------------------------
# Config
# ------------------------
model_name = "huawei-noah/TinyBERT_General_4L_312D"
batch_size = 64          # adjust if OOM
seq_length = 128
lr = 5e-5
epochs = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# Load tokenizer + model
# ------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)
model.to(device)

# ------------------------
# Load dataset
# ------------------------
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

def tokenize_fn(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=seq_length
    )

tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
tokenized.set_format("torch")

# ------------------------
# Dynamic MLM masking
# ------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15,
)

train_loader = DataLoader(
    tokenized["train"],
    batch_size=batch_size,
    shuffle=True,
    collate_fn=data_collator
)

# ------------------------
# Optimizer + Scheduler
# ------------------------
optimizer = AdamW(model.parameters(), lr=lr)
total_steps = len(train_loader) * epochs
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=0.1 * total_steps,
    num_training_steps=total_steps
)

# ------------------------
# Mixed precision
# ------------------------
scaler = torch.cuda.amp.GradScaler()

# ------------------------
# Training loop
# ------------------------
model.train()

for epoch in range(epochs):
    loop = tqdm(train_loader)
    for batch in loop:
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.cuda.amp.autocast():
            outputs = model(**batch)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

        loop.set_description(f"Epoch {epoch}")
        loop.set_postfix(loss=loss.item())

# ------------------------
# Save model
# ------------------------
model.save_pretrained("./tinybert-mlm")
tokenizer.save_pretrained("./tinybert-mlm")