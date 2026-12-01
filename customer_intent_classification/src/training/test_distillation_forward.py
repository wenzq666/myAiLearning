import os

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer

from src.config import Config
from src.data_process.data_loader import load_cic_dataset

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
# 1. Config
# ============================================================

config = Config()

device = config.device

print("Device:", device)


# ============================================================
# 2. Path
# ============================================================

# TinyBERT 原始预训练模型目录
tinybert_path = os.path.join(
    config.BASE_DIR,
    "models",
    "bert",
    "chinese-tinybert-4l"
)

# Teacher：Label Semantic MacBERT
teacher_model_path = os.path.join(
    config.bert_save_model,
    "macbert_clean_label_semantic_best.pt"
)

# Student：已经 Fine-tune 好的 TinyBERT
student_model_path = os.path.join(
    config.bert_save_model,
    "tinybert_finetune_best.pt"
)

print("\n===== Model Path =====")
print("Teacher:", teacher_model_path)
print("Student:", student_model_path)


# ============================================================
# 3. Data
# ============================================================

# 读取原始 dev
_, dev_df, _ = load_cic_dataset()

# 使用清洗后的 train
train_path = os.path.join(
    config.PROCESSED_DATA_DIR,
    "train_clean.csv"
)

train_df = pd.read_csv(
    train_path
)

num_classes = train_df[
    "label"
].nunique()

print("\n===== Dataset =====")
print("Train Samples:", len(train_df))
print("Dev Samples:", len(dev_df))
print("Num Classes:", num_classes)


# ============================================================
# 4. Tokenizer
# ============================================================

# Teacher 使用 MacBERT tokenizer
teacher_tokenizer = config.tokenizer

# Student 使用 TinyBERT tokenizer
student_tokenizer = AutoTokenizer.from_pretrained(
    tinybert_path
)


# ============================================================
# 5. DataLoader
# ============================================================

train_loader, dev_loader = (
    create_distillation_dataloaders(
        train_df=train_df,
        dev_df=dev_df,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tokenizer,
        batch_size=16,
        max_length=64
    )
)

# 取一个 batch
batch = next(
    iter(train_loader)
)


# ============================================================
# 6. 数据移动到 GPU
# ============================================================

teacher_input_ids = batch[
    "teacher_input_ids"
].to(device)

teacher_attention_mask = batch[
    "teacher_attention_mask"
].to(device)

student_input_ids = batch[
    "student_input_ids"
].to(device)

student_attention_mask = batch[
    "student_attention_mask"
].to(device)

labels = batch[
    "label"
].to(device)


print("\n===== Batch =====")

print(
    "Teacher Input:",
    teacher_input_ids.shape
)

print(
    "Student Input:",
    student_input_ids.shape
)

print(
    "Label:",
    labels.shape
)


# ============================================================
# 7. 加载 Teacher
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

# Teacher 永远不训练
teacher.eval()

for param in teacher.parameters():
    param.requires_grad = False

print("Teacher loaded.")
print("Teacher checkpoint:", teacher_model_path)


# ============================================================
# 8. 加载 Student
# ============================================================

print("\n===== Load Student =====")

# ------------------------------------------------------------
# 8.1 先创建与普通 Fine-tune 时完全相同的模型结构
# ------------------------------------------------------------

student = TinyBertClassifier(
    model_path=tinybert_path,
    num_classes=num_classes
)


# ------------------------------------------------------------
# 8.2 关键：
#     加载之前训练好的 tinybert_finetune_best.pt
# ------------------------------------------------------------

student_state_dict = torch.load(
    student_model_path,
    map_location=device,
    weights_only=True
)

student.load_state_dict(
    student_state_dict
)


# ------------------------------------------------------------
# 8.3 移动到 GPU
# ------------------------------------------------------------

student.to(device)


# ------------------------------------------------------------
# 8.4 当前先 eval
#
#     因为我们现在只是验证 checkpoint，
#     还没有正式开始知识蒸馏训练。
# ------------------------------------------------------------

student.eval()


print("Student loaded.")
print(
    "Student initialized from:",
    student_model_path
)


# ============================================================
# 9. Teacher Forward
# ============================================================

print("\n===== Teacher Forward =====")

with torch.no_grad():

    teacher_output = teacher(
        input_ids=teacher_input_ids,
        attention_mask=teacher_attention_mask
    )

    teacher_logits = teacher_output[
        "classification_logits"
    ]


# ============================================================
# 10. Student Forward
# ============================================================

print("\n===== Student Forward =====")

with torch.no_grad():

    student_logits = student(
        input_ids=student_input_ids,
        attention_mask=student_attention_mask
    )


# ============================================================
# 11. Shape
# ============================================================

print("\n===== Logits Shape =====")

print(
    "Teacher logits:",
    teacher_logits.shape
)

print(
    "Student logits:",
    student_logits.shape
)


# ============================================================
# 12. 第一条样本预测
# ============================================================

teacher_pred = torch.argmax(
    teacher_logits,
    dim=-1
)

student_pred = torch.argmax(
    student_logits,
    dim=-1
)


print("\n===== First Sample =====")

print(
    "True Label:",
    labels[0].item()
)

print(
    "Teacher Pred:",
    teacher_pred[0].item()
)

print(
    "Student Pred:",
    student_pred[0].item()
)


# ============================================================
# 13. Trainable Parameters
# ============================================================

teacher_trainable = sum(
    p.numel()
    for p in teacher.parameters()
    if p.requires_grad
)

student_trainable = sum(
    p.numel()
    for p in student.parameters()
    if p.requires_grad
)


print("\n===== Trainable Parameters =====")

print(
    "Teacher Trainable:",
    teacher_trainable
)

print(
    "Student Trainable:",
    student_trainable
)


# ============================================================
# 14. Shape Check
# ============================================================

assert teacher_logits.shape == (
    16,
    num_classes
)

assert student_logits.shape == (
    16,
    num_classes
)

assert teacher_trainable == 0

print("\n✓ Forward Test Passed")


# ============================================================
# 15. Knowledge Distillation Loss Test
# ============================================================

print("\n===== Distillation Loss Test =====")


# ------------------------------------------------------------
# 15.1 蒸馏超参数
# ------------------------------------------------------------

T = 2.0

alpha = 0.7


# ------------------------------------------------------------
# 15.2
# Student 切换回 train
#
# 因为下面要测试反向传播
# ------------------------------------------------------------

student.train()


# ------------------------------------------------------------
# 15.3 重新计算 Student logits
#
# 注意：
# 前面的 student_logits 是在 no_grad() 中计算的，
# 不能拿它做 backward。
#
# 所以这里必须重新 forward 一次。
# ------------------------------------------------------------

student_logits_for_loss = student(
    input_ids=student_input_ids,
    attention_mask=student_attention_mask
)


# ------------------------------------------------------------
# 15.4 Hard Loss
#
# Student 与真实 Label 比较
# ------------------------------------------------------------

criterion = nn.CrossEntropyLoss()

hard_loss = criterion(
    student_logits_for_loss,
    labels
)


# ------------------------------------------------------------
# 15.5 Teacher Soft Distribution
#
# Teacher 不需要梯度
# ------------------------------------------------------------

with torch.no_grad():

    teacher_probs = F.softmax(
        teacher_logits / T,
        dim=-1
    )


# ------------------------------------------------------------
# 15.6 Student Soft Distribution
# ------------------------------------------------------------

student_log_probs = F.log_softmax(
    student_logits_for_loss / T,
    dim=-1
)


# ------------------------------------------------------------
# 15.7 KL Divergence
#
# Student 学习 Teacher 的完整 118 类概率分布
# ------------------------------------------------------------

soft_loss = F.kl_div(
    input=student_log_probs,
    target=teacher_probs,
    reduction="batchmean"
)


# ------------------------------------------------------------
# 15.8 Temperature Compensation
# ------------------------------------------------------------

soft_loss = (
    soft_loss * (T ** 2)
)


# ------------------------------------------------------------
# 15.9 Total Loss
#
# alpha = 0.7
#
# 30% Ground Truth
# 70% Teacher Knowledge
# ------------------------------------------------------------

loss = (
    (1.0 - alpha) * hard_loss
    +
    alpha * soft_loss
)


# ------------------------------------------------------------
# 15.10 Print Loss
# ------------------------------------------------------------

print(
    "Hard Loss:",
    hard_loss.item()
)

print(
    "Soft Loss:",
    soft_loss.item()
)

print(
    "Total Loss:",
    loss.item()
)


# ============================================================
# 16. Probability Check
# ============================================================

print("\n===== Probability Check =====")

print(
    "Teacher probability sum:",
    teacher_probs[0].sum().item()
)

print(
    "Student probability sum:",
    student_log_probs[0]
    .exp()
    .sum()
    .item()
)


# ============================================================
# 17. Gradient Check
# ============================================================

student.zero_grad()

loss.backward()


student_has_grad = any(
    p.grad is not None
    for p in student.parameters()
)

teacher_has_grad = any(
    p.grad is not None
    for p in teacher.parameters()
)


print("\n===== Gradient Check =====")

print(
    "Student Has Gradient:",
    student_has_grad
)

print(
    "Teacher Has Gradient:",
    teacher_has_grad
)


assert student_has_grad is True

assert teacher_has_grad is False


print(
    "\n✓ Distillation Loss Test Passed"
)