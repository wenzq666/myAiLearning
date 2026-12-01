import os
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.optim import AdamW
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

from src.config import Config

from src.models.tinybert_classifier import (
    TinyBertClassifier
)

from src.data_process.data_loader import load_cic_dataset

from src.dataset.tinybert_dataset import (
    create_tinybert_dataloaders
)


# ============================================================
# 1. Config
# ============================================================

config = Config()

TINYBERT_PATH = os.path.join(
    config.BASE_DIR,
    "models",
    "bert",
    "chinese-tinybert-4l"
)

MODEL_SAVE_PATH = os.path.join(
    config.bert_save_model,
    "tinybert_finetune_best.pt"
)


# ============================================================
# 2. Seed
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Evaluate
# ============================================================

def evaluate(
        model,
        dataloader,
        device
):

    model.eval()

    all_labels = []
    all_preds = []

    with torch.no_grad():

        for batch in dataloader:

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

            preds = torch.argmax(
                logits,
                dim=-1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_preds.extend(
                preds.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_preds
    )

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1


# ============================================================
# 4. Train
# ============================================================

def train():

    set_seed(42)

    device = config.device

    print("===== TinyBERT Fine-tune =====")
    print("Device:", device)
    print("TinyBERT:", TINYBERT_PATH)

    # ========================================================
    # Data
    # ========================================================

    # 先读取原始数据
    train_df, dev_df, _ = load_cic_dataset()

    # 使用清洗后的 Train
    clean_train_path = os.path.join(
        config.PROCESSED_DATA_DIR,
        "train_clean.csv"
    )

    train_df = pd.read_csv(
        clean_train_path
    )

    print("Train Samples:", len(train_df))
    print("Dev Samples:", len(dev_df))

    num_classes = train_df[
        "label"
    ].nunique()

    print("Classes:", num_classes)

    # ========================================================
    # TinyBERT Tokenizer
    # ========================================================

    tokenizer = AutoTokenizer.from_pretrained(
        TINYBERT_PATH
    )

    # ========================================================
    # DataLoader
    # ========================================================

    train_loader, dev_loader = (
        create_tinybert_dataloaders(
            train_df=train_df,
            dev_df=dev_df,
            tokenizer=tokenizer,
            batch_size=32,
            max_length=64
        )
    )

    # ========================================================
    # Model
    # ========================================================

    model = TinyBertClassifier(
        model_path=TINYBERT_PATH,
        num_classes=num_classes
    )

    model.to(device)

    # ========================================================
    # Loss
    # ========================================================

    criterion = nn.CrossEntropyLoss()

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = AdamW(
        model.parameters(),
        lr=3e-5,
        weight_decay=0.01
    )

    epochs = 10

    total_steps = (
        len(train_loader) * epochs
    )

    scheduler = (
        get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(
                total_steps * 0.1
            ),
            num_training_steps=total_steps
        )
    )

    # ========================================================
    # Early Stopping
    # ========================================================

    best_f1 = 0.0

    patience = 2

    no_improve = 0

    # ========================================================
    # Training
    # ========================================================

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for batch in progress_bar:

            input_ids = batch[
                "input_ids"
            ].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)

            # -----------------------------------------------
            # Forward
            # -----------------------------------------------

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # -----------------------------------------------
            # Loss
            # -----------------------------------------------

            loss = criterion(
                logits,
                labels
            )

            # -----------------------------------------------
            # Backward
            # -----------------------------------------------

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            scheduler.step()

            total_loss += loss.item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        # ====================================================
        # Dev
        # ====================================================

        accuracy, macro_f1 = evaluate(
            model,
            dev_loader,
            device
        )

        avg_loss = (
            total_loss /
            len(train_loader)
        )

        print(
            f"\n===== Epoch {epoch + 1} ====="
        )

        print(
            f"Train Loss   : {avg_loss:.4f}"
        )

        print(
            f"Dev Accuracy : {accuracy:.4f}"
        )

        print(
            f"Dev Macro-F1 : {macro_f1:.4f}"
        )

        # ====================================================
        # Save
        # ====================================================

        if macro_f1 > best_f1:

            best_f1 = macro_f1

            no_improve = 0

            torch.save(
                model.state_dict(),
                MODEL_SAVE_PATH
            )

            print(
                "Save Best Model:",
                MODEL_SAVE_PATH
            )

        else:

            no_improve += 1

            print(
                f"No Improve: "
                f"{no_improve}/{patience}"
            )

        if no_improve >= patience:

            print("Early Stopping.")

            break

    print(
        "\n===== Training Finished ====="
    )

    print(
        f"Best Macro-F1: {best_f1:.4f}"
    )


if __name__ == "__main__":
    train()