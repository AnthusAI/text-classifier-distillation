"""
Multi-task dataset for training.
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from typing import List, Dict, Tuple
from pathlib import Path
import random


class MultiTaskDataset(Dataset):
    """Dataset that samples from multiple tasks."""

    def __init__(
        self,
        data_dir: Path,
        task_names: List[str],
        tokenizer,
        max_length: int,
        split: str = 'train'
    ):
        """
        Initialize multi-task dataset.

        Args:
            data_dir: Directory containing task subdirectories
            task_names: List of task IDs
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            split: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir)
        self.task_names = task_names
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split

        # Load all examples
        self.examples = []  # List of (text, label, task_name)

        for task_name in task_names:
            task_dir = self.data_dir / task_name / split

            # Load positive examples
            pos_file = task_dir / 'positive.txt'
            if pos_file.exists():
                examples = self._load_text_file(pos_file)
                self.examples.extend([(text, 1, task_name) for text in examples])

            # Load negative examples
            neg_file = task_dir / 'negative.txt'
            if neg_file.exists():
                examples = self._load_text_file(neg_file)
                self.examples.extend([(text, 0, task_name) for text in examples])

        # Shuffle examples
        random.shuffle(self.examples)

        print(f"✓ Loaded {len(self.examples)} examples for {split} split")
        print(f"  Tasks: {task_names}")

    def _load_text_file(self, file_path: Path) -> List[str]:
        """Load texts from plain text file (one per line)."""
        texts = []
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
        return texts

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        """Get a single example."""
        text, label, task_name = self.examples[idx]

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long),
            'task_name': task_name
        }


def create_dataloaders(
    data_dir: str,
    task_names: List[str],
    tokenizer,
    max_length: int,
    batch_size: int,
    validation_split: float = 0.1,
    test_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        data_dir: Directory with training data
        task_names: List of task IDs
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        batch_size: Batch size
        validation_split: Fraction for validation
        test_split: Fraction for test

    Returns:
        (train_loader, val_loader, test_loader)
    """
    # Create datasets for each split
    train_dataset = MultiTaskDataset(
        data_dir=data_dir,
        task_names=task_names,
        tokenizer=tokenizer,
        max_length=max_length,
        split='train'
    )

    val_dataset = MultiTaskDataset(
        data_dir=data_dir,
        task_names=task_names,
        tokenizer=tokenizer,
        max_length=max_length,
        split='val'
    )

    test_dataset = MultiTaskDataset(
        data_dir=data_dir,
        task_names=task_names,
        tokenizer=tokenizer,
        max_length=max_length,
        split='test'
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # SageMaker training jobs work better with 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
