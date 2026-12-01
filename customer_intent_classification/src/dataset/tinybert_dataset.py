import torch

from torch.utils.data import Dataset, DataLoader


class TinyBERTDataset(Dataset):

    def __init__(
            self,
            df,
            tokenizer,
            max_length=64
    ):

        self.sentences = df["sentence"].tolist()
        self.labels = df["label"].tolist()

        self.tokenizer = tokenizer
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

        encoding = self.tokenizer(
            sentence,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {

            "input_ids":
                encoding["input_ids"].squeeze(0),

            "attention_mask":
                encoding["attention_mask"].squeeze(0),

            "label":
                torch.tensor(
                    label,
                    dtype=torch.long
                )
        }


def create_tinybert_dataloaders(
        train_df,
        dev_df,
        tokenizer,
        batch_size=32,
        max_length=64
):

    train_dataset = TinyBERTDataset(
        train_df,
        tokenizer,
        max_length
    )

    dev_dataset = TinyBERTDataset(
        dev_df,
        tokenizer,
        max_length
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