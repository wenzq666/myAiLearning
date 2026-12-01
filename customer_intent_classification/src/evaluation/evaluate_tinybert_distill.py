import os

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)
from transformers import AutoTokenizer

from src.config import Config
from src.data_process.data_loader import load_cic_dataset
from src.dataset.tinybert_dataset import TinyBERTDataset
from src.models.tinybert_classifier import TinyBertClassifier

from torch.utils.data import DataLoader


# ============================================================
# 1. Config
# ============================================================

config = Config()

device = config.device

print("Device:", device)


# ============================================================
# 2. Path
# ============================================================

tinybert_path = os.path.join(
    config.BASE_DIR,
    "models",
    "bert",
    "chinese-tinybert-4l"
)

checkpoint_path = os.path.join(
    config.bert_save_model,
    "tinybert_distill_best.pt"
)


print(
    "Checkpoint:",
    checkpoint_path
)


# ============================================================
# 3. Dev Data
# ============================================================

_, dev_df, _ = load_cic_dataset()

print(
    "Dev Samples:",
    len(dev_df)
)

num_classes = 118


# ============================================================
# 4. Tokenizer
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    tinybert_path
)


# ============================================================
# 5. Dataset
# ============================================================

dev_dataset = TinyBERTDataset(
    df=dev_df,
    tokenizer=tokenizer,
    max_length=64
)


dev_loader = DataLoader(
    dev_dataset,
    batch_size=32,
    shuffle=False
)


# ============================================================
# 6. Model
# ============================================================

model = TinyBertClassifier(
    model_path=tinybert_path,
    num_classes=num_classes
)


model.load_state_dict(
    torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
)


model.to(device)

model.eval()


print(
    "KD Student loaded."
)


# ============================================================
# 7. Evaluation
# ============================================================

all_labels = []

all_predictions = []


with torch.no_grad():

    for batch in dev_loader:

        input_ids = batch[
            "input_ids"
        ].to(device)

        attention_mask = batch[
            "attention_mask"
        ].to(device)

        labels = batch[
            "label"
        ].to(device)


        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )


        predictions = torch.argmax(
            logits,
            dim=-1
        )


        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# ============================================================
# 8. Metrics
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)


macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


print(
    "\n===== KD Student Dev Result ====="
)

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Macro-F1 : {macro_f1:.4f}"
)


# ============================================================
# 9. Classification Report
# ============================================================

print(
    "\n===== Classification Report ====="
)

print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )
)