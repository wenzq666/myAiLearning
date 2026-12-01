import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup
)

from torch.optim import AdamW

from src.config import Config

from src.data_process.data_loader import (
    load_cic_dataset
)

from src.dataset.distillation_dataset import (
    create_distillation_dataloaders
)

from src.models.label_semantic_macbert import (
    LabelSemanticMacBERT
)

from src.models.tinybert_classifier import (
    TinyBertClassifier
)


# ============================================================
# 1. Random Seed
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


set_seed(42)


# ============================================================
# 2. Config
# ============================================================

config = Config()

device = config.device

print("Device:", device)


# ============================================================
# 3. Training Hyperparameters
# ============================================================

BATCH_SIZE = 16

MAX_LENGTH = 64

LEARNING_RATE = 3e-5

EPOCHS = 10

PATIENCE = 2

# Knowledge Distillation Temperature
KD_TEMPERATURE = 2.0

# Soft Loss 权重
KD_ALPHA = 0.7


# ============================================================
# 4. Path
# ============================================================

tinybert_path = os.path.join(
    config.BASE_DIR,
    "models",
    "bert",
    "chinese-tinybert-4l"
)


# Teacher
teacher_model_path = os.path.join(
    config.bert_save_model,
    "macbert_clean_label_semantic_best.pt"
)


# 普通 Fine-tune TinyBERT
student_finetune_path = os.path.join(
    config.bert_save_model,
    "tinybert_finetune_best.pt"
)


# KD 最终保存位置
student_distill_path = os.path.join(
    config.bert_save_model,
    "tinybert_distill_best.pt"
)


print("\n===== Model Path =====")

print(
    "Teacher:",
    teacher_model_path
)

print(
    "Student Init:",
    student_finetune_path
)

print(
    "KD Save:",
    student_distill_path
)


# ============================================================
# 5. Data
# ============================================================

_, dev_df, _ = load_cic_dataset()


clean_train_path = os.path.join(
    config.PROCESSED_DATA_DIR,
    "train_clean.csv"
)


train_df = pd.read_csv(
    clean_train_path
)


num_classes = train_df[
    "label"
].nunique()


print("\n===== Dataset =====")

print(
    "Train Samples:",
    len(train_df)
)

print(
    "Dev Samples:",
    len(dev_df)
)

print(
    "Num Classes:",
    num_classes
)


# ============================================================
# 6. Tokenizer
# ============================================================

teacher_tokenizer = (
    config.tokenizer
)


student_tokenizer = (
    AutoTokenizer.from_pretrained(
        tinybert_path
    )
)


# ============================================================
# 7. DataLoader
# ============================================================

train_loader, dev_loader = (
    create_distillation_dataloaders(
        train_df=train_df,
        dev_df=dev_df,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tokenizer,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH
    )
)


print(
    "Train Batches:",
    len(train_loader)
)

print(
    "Dev Batches:",
    len(dev_loader)
)


# ============================================================
# 8. Teacher
# ============================================================

print("\n===== Load Teacher =====")


teacher = LabelSemanticMacBERT(
    bert_path=config.bert_path,
    num_classes=num_classes,
    temperature=0.05
)


teacher.load_state_dict(
    torch.load(
        teacher_model_path,
        map_location=device,
        weights_only=True
    )
)


teacher.to(device)


# Teacher 永远 eval
teacher.eval()


# Teacher 永远冻结
for param in teacher.parameters():

    param.requires_grad = False


print("Teacher loaded and frozen.")


# ============================================================
# 9. Student
# ============================================================

print("\n===== Load Student =====")


student = TinyBertClassifier(
    model_path=tinybert_path,
    num_classes=num_classes
)


# ------------------------------------------------------------
# 加载普通 Fine-tune 后的 TinyBERT
# ------------------------------------------------------------

student.load_state_dict(
    torch.load(
        student_finetune_path,
        map_location=device,
        weights_only=True
    )
)


student.to(device)


print(
    "Student initialized from:",
    student_finetune_path
)


# ============================================================
# 10. Optimizer
# ============================================================

optimizer = AdamW(
    student.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 11. Scheduler
# ============================================================

total_steps = (
    len(train_loader)
    * EPOCHS
)


warmup_steps = int(
    total_steps * 0.1
)


scheduler = (
    get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
)


print("\n===== Training Config =====")

print(
    "Batch Size:",
    BATCH_SIZE
)

print(
    "Learning Rate:",
    LEARNING_RATE
)

print(
    "Epochs:",
    EPOCHS
)

print(
    "KD Temperature:",
    KD_TEMPERATURE
)

print(
    "KD Alpha:",
    KD_ALPHA
)

print(
    "Warmup Steps:",
    warmup_steps
)

print(
    "Total Steps:",
    total_steps
)


# ============================================================
# 12. Hard Loss
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 13. Train One Epoch
# ============================================================

def train_one_epoch():

    # Student 训练
    student.train()

    # Teacher 始终 eval
    teacher.eval()

    total_loss = 0.0

    total_hard_loss = 0.0

    total_soft_loss = 0.0


    for batch in train_loader:

        # ====================================================
        # Teacher Input
        # ====================================================

        teacher_input_ids = batch[
            "teacher_input_ids"
        ].to(device)

        teacher_attention_mask = batch[
            "teacher_attention_mask"
        ].to(device)


        # ====================================================
        # Student Input
        # ====================================================

        student_input_ids = batch[
            "student_input_ids"
        ].to(device)

        student_attention_mask = batch[
            "student_attention_mask"
        ].to(device)


        # ====================================================
        # Ground Truth
        # ====================================================

        labels = batch[
            "label"
        ].to(device)


        # ====================================================
        # 清空 Student 梯度
        # ====================================================

        optimizer.zero_grad()


        # ====================================================
        # Teacher Forward
        #
        # Teacher 不参与反向传播
        # ====================================================

        with torch.no_grad():

            teacher_output = teacher(
                input_ids=teacher_input_ids,
                attention_mask=teacher_attention_mask
            )

            teacher_logits = (
                teacher_output[
                    "classification_logits"
                ]
            )


        # ====================================================
        # Student Forward
        # ====================================================

        student_logits = student(
            input_ids=student_input_ids,
            attention_mask=student_attention_mask
        )


        # ====================================================
        # Hard Loss
        #
        # Student vs Ground Truth
        # ====================================================

        hard_loss = criterion(
            student_logits,
            labels
        )


        # ====================================================
        # Teacher Soft Distribution
        # ====================================================

        teacher_probs = F.softmax(
            teacher_logits
            / KD_TEMPERATURE,
            dim=-1
        )


        # ====================================================
        # Student Soft Distribution
        # ====================================================

        student_log_probs = (
            F.log_softmax(
                student_logits
                / KD_TEMPERATURE,
                dim=-1
            )
        )


        # ====================================================
        # Soft Loss
        #
        # KL(Student || Teacher)
        # ====================================================

        soft_loss = F.kl_div(
            input=student_log_probs,
            target=teacher_probs,
            reduction="batchmean"
        )


        # Temperature Compensation
        soft_loss = (
            soft_loss
            * (KD_TEMPERATURE ** 2)
        )


        # ====================================================
        # Total Loss
        # ====================================================

        loss = (
            (1.0 - KD_ALPHA)
            * hard_loss
            +
            KD_ALPHA
            * soft_loss
        )


        # ====================================================
        # Backward
        # ====================================================

        loss.backward()


        # ====================================================
        # Gradient Clipping
        # ====================================================

        torch.nn.utils.clip_grad_norm_(
            student.parameters(),
            max_norm=1.0
        )


        # ====================================================
        # Update Student
        # ====================================================

        optimizer.step()

        scheduler.step()


        # ====================================================
        # Statistics
        # ====================================================

        total_loss += (
            loss.item()
        )

        total_hard_loss += (
            hard_loss.item()
        )

        total_soft_loss += (
            soft_loss.item()
        )


    num_batches = len(
        train_loader
    )


    return (
        total_loss / num_batches,
        total_hard_loss / num_batches,
        total_soft_loss / num_batches
    )


# ============================================================
# 14. Evaluation
# ============================================================

def evaluate():

    student.eval()

    all_labels = []

    all_predictions = []


    with torch.no_grad():

        for batch in dev_loader:

            student_input_ids = batch[
                "student_input_ids"
            ].to(device)

            student_attention_mask = batch[
                "student_attention_mask"
            ].to(device)

            labels = batch[
                "label"
            ].to(device)


            logits = student(
                input_ids=student_input_ids,
                attention_mask=student_attention_mask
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


    return accuracy, macro_f1


# ============================================================
# 15. Before KD Evaluation
# ============================================================

print(
    "\n===== Before Distillation ====="
)


before_accuracy, before_f1 = (
    evaluate()
)


print(
    f"Dev Accuracy : "
    f"{before_accuracy:.4f}"
)

print(
    f"Dev Macro-F1 : "
    f"{before_f1:.4f}"
)


# ============================================================
# 16. Training
# ============================================================

best_macro_f1 = before_f1

patience_counter = 0


print(
    "\n===== Start Distillation ====="
)


for epoch in range(
    1,
    EPOCHS + 1
):

    print(
        f"\n===== Epoch "
        f"{epoch}/{EPOCHS} ====="
    )


    # ========================================================
    # Train
    # ========================================================

    (
        train_loss,
        hard_loss,
        soft_loss
    ) = train_one_epoch()


    # ========================================================
    # Dev
    # ========================================================

    dev_accuracy, dev_macro_f1 = (
        evaluate()
    )


    # ========================================================
    # Print
    # ========================================================

    print(
        f"Train Loss      : "
        f"{train_loss:.4f}"
    )

    print(
        f"Hard Loss       : "
        f"{hard_loss:.4f}"
    )

    print(
        f"Soft Loss       : "
        f"{soft_loss:.4f}"
    )

    print(
        f"Dev Accuracy    : "
        f"{dev_accuracy:.4f}"
    )

    print(
        f"Dev Macro-F1    : "
        f"{dev_macro_f1:.4f}"
    )


    # ========================================================
    # Save Best
    # ========================================================

    if dev_macro_f1 > best_macro_f1:

        best_macro_f1 = (
            dev_macro_f1
        )

        patience_counter = 0


        torch.save(
            student.state_dict(),
            student_distill_path
        )


        print(
            "Save Best KD Model:",
            student_distill_path
        )


    else:

        patience_counter += 1

        print(
            "No Improvement:",
            f"{patience_counter}/"
            f"{PATIENCE}"
        )


    # ========================================================
    # Early Stopping
    # ========================================================

    if (
        patience_counter
        >= PATIENCE
    ):

        print(
            "\nEarly Stopping."
        )

        break


# ============================================================
# 17. Finished
# ============================================================

print(
    "\n===== Distillation Finished ====="
)

print(
    f"Before KD Macro-F1: "
    f"{before_f1:.4f}"
)

print(
    f"Best KD Macro-F1  : "
    f"{best_macro_f1:.4f}"
)

print(
    "Best KD Model:",
    student_distill_path
)