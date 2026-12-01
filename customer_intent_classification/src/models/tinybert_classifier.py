import torch
import torch.nn as nn

from transformers import AutoModel


class TinyBertClassifier(nn.Module):
    """
    轻量级 Student 模型

    Architecture:
        Text
          ↓
        TinyBERT
          ↓
        Mean Pooling
          ↓
        Dropout
          ↓
        Linear
          ↓
        118 Intent
    """

    def __init__(
            self,
            model_path,
            num_classes,
            dropout=0.1
    ):
        super().__init__()

        # ====================================================
        # 1. TinyBERT Encoder
        # ====================================================

        self.bert = AutoModel.from_pretrained(
            model_path
        )

        hidden_size = self.bert.config.hidden_size

        # ====================================================
        # 2. Dropout
        # ====================================================

        self.dropout = nn.Dropout(dropout)

        # ====================================================
        # 3. Classification Head
        # ====================================================

        self.classifier = nn.Linear(
            hidden_size,
            num_classes
        )

    @staticmethod
    def mean_pooling(
            last_hidden_state,
            attention_mask
    ):
        """
        对有效 Token 做 Mean Pooling
        """

        mask = (
            attention_mask
            .unsqueeze(-1)
            .float()
        )

        hidden = (
            last_hidden_state * mask
        )

        summed = hidden.sum(dim=1)

        count = (
            mask
            .sum(dim=1)
            .clamp(min=1e-9)
        )

        return summed / count

    def forward(
            self,
            input_ids,
            attention_mask
    ):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled = self.mean_pooling(
            outputs.last_hidden_state,
            attention_mask
        )

        pooled = self.dropout(pooled)

        logits = self.classifier(pooled)

        return logits