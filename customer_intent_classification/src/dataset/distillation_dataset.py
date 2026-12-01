import torch
from torch.utils.data import Dataset, DataLoader


class DistillationDataset(Dataset):
    """
    知识蒸馏专用 Dataset

    同一个 sentence 分别经过：
        1. Teacher Tokenizer（MacBERT）
        2. Student Tokenizer（TinyBERT）

    最终同时返回 Teacher 和 Student 所需要的输入。
    """

    def __init__(
            self,
            df,
            teacher_tokenizer,
            student_tokenizer,
            max_length=64
    ):
        self.sentences = df["sentence"].tolist()
        self.labels = df["label"].tolist()

        self.teacher_tokenizer = teacher_tokenizer
        self.student_tokenizer = student_tokenizer

        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):

        sentence = str(
            self.sentences[index]
        )

        label = int(
            self.labels[index]
        )

        # ====================================================
        # 1. Teacher：MacBERT Tokenizer
        # ====================================================

        teacher_encoding = self.teacher_tokenizer(
            sentence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # ====================================================
        # 2. Student：TinyBERT Tokenizer
        # ====================================================

        student_encoding = self.student_tokenizer(
            sentence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # ====================================================
        # 3. Return
        # ====================================================

        return {
            # Teacher
            "teacher_input_ids":
                teacher_encoding["input_ids"].squeeze(0),

            "teacher_attention_mask":
                teacher_encoding["attention_mask"].squeeze(0),

            # Student
            "student_input_ids":
                student_encoding["input_ids"].squeeze(0),

            "student_attention_mask":
                student_encoding["attention_mask"].squeeze(0),

            # Ground Truth
            "label": torch.tensor(
                label,
                dtype=torch.long
            )
        }


def create_distillation_dataloaders(
        train_df,
        dev_df,
        teacher_tokenizer,
        student_tokenizer,
        batch_size=16,
        max_length=64
):
    """
    创建知识蒸馏 Train / Dev DataLoader
    """

    train_dataset = DistillationDataset(
        df=train_df,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tokenizer,
        max_length=max_length
    )

    dev_dataset = DistillationDataset(
        df=dev_df,
        teacher_tokenizer=teacher_tokenizer,
        student_tokenizer=student_tokenizer,
        max_length=max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, dev_loader



if __name__ == "__main__":

    import os
    import pandas as pd

    from transformers import AutoTokenizer

    from src.config import Config
    from src.data_process.data_loader import load_cic_dataset

    config = Config()

    # ========================================================
    # 1. Data
    # ========================================================

    _, dev_df, _ = load_cic_dataset()

    train_path = os.path.join(
        config.PROCESSED_DATA_DIR,
        "train_clean.csv"
    )

    train_df = pd.read_csv(
        train_path
    )

    # ========================================================
    # 2. Teacher Tokenizer
    # ========================================================

    teacher_tokenizer = config.tokenizer

    # ========================================================
    # 3. Student Tokenizer
    # ========================================================

    tinybert_path = os.path.join(
        config.BASE_DIR,
        "models",
        "bert",
        "chinese-tinybert-4l"
    )

    student_tokenizer = AutoTokenizer.from_pretrained(
        tinybert_path
    )

    # ========================================================
    # 4. DataLoader
    # ========================================================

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

    # ========================================================
    # 5. 取一个 Batch
    # ========================================================

    batch = next(
        iter(train_loader)
    )

    # ========================================================
    # 6. 检查 Shape
    # ========================================================

    print(
        "teacher_input_ids:",
        batch["teacher_input_ids"].shape
    )

    print(
        "teacher_attention_mask:",
        batch["teacher_attention_mask"].shape
    )

    print(
        "student_input_ids:",
        batch["student_input_ids"].shape
    )

    print(
        "student_attention_mask:",
        batch["student_attention_mask"].shape
    )

    print(
        "label:",
        batch["label"].shape
    )

    # ========================================================
    # 7. Decode 第一条
    # ========================================================

    print("\n===== Teacher Decode =====")

    print(
        teacher_tokenizer.decode(
            batch["teacher_input_ids"][0],
            skip_special_tokens=True
        )
    )

    print("\n===== Student Decode =====")

    print(
        student_tokenizer.decode(
            batch["student_input_ids"][0],
            skip_special_tokens=True
        )
    )

    print(
        "\nLabel:",
        batch["label"][0].item()
    )