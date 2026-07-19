
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from pathlib import Path


class TextDataset(Dataset):
    @staticmethod
    def training_files(data_dir: str | Path) -> list[Path]:
        directory = Path(data_dir)
        files = sorted(path for path in directory.glob("*.train.txt") if path.is_file())
        if not files:
            raise FileNotFoundError(f"No *.train.txt files found in {directory}")
        return files

    def __init__(self, data_dir: str | Path, seq_len: int, tokenizer_path: str | Path):
        self.seq_len = seq_len
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

        texts = []
        for path in self.training_files(data_dir):
            with path.open("r", encoding="utf-8") as data_file:
                texts.append(data_file.read())

        full_text = "\n".join(texts)

        tokens = self.tokenizer(full_text, return_tensors="pt")["input_ids"][0]
        self.chunks = tokens.unfold(0, seq_len + 1, seq_len + 1)

    def __len__(self):
        return self.chunks.size(0)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        x = chunk[:-1]
        y = chunk[1:]
        return {
            "input_ids": x,
            "labels": y
        }
