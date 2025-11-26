#!/usr/bin/env python3
"""
Create hard negatives by mixing other tasks' positive examples as negatives.

This is CRITICAL for multi-task learning to avoid the "specific query vs generic factoid"
shortcut that causes all tasks to predict the same class.

Strategy:
- For each task, create negatives that are 50% hard negatives (other tasks' positives)
  and 50% easy negatives (genuinely unrelated text)
"""
import argparse
import random
from pathlib import Path
from typing import List, Dict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import Config
from rich.console import Console

console = Console()


def load_examples(file_path: Path) -> List[str]:
    """Load examples from a file."""
    examples = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(line)
    return examples


def save_examples(file_path: Path, examples: List[str]):
    """Save examples to a file."""
    with open(file_path, 'w') as f:
        for example in examples:
            f.write(example + '\n')


def create_hard_negatives(config: Config, data_dir: Path, hard_negative_ratio: float = 0.5):
    """
    Create hard negatives for each task by sampling from other tasks' positives.

    Args:
        config: Configuration object
        data_dir: Root data directory (e.g., data/local)
        hard_negative_ratio: Proportion of negatives that should be hard (0.0-1.0)
    """
    console.print("\n[bold magenta2]Creating Hard Negatives[/bold magenta2]")
    console.print("[dim]" + "─" * 60 + "[/dim]\n")

    # Load all positive examples for all tasks
    all_positives: Dict[str, List[str]] = {}

    console.print("[cyan]Loading positive examples from all tasks...[/cyan]")
    for task in config.tasks:
        task_dir = data_dir / task.id

        # Collect positives from all splits
        all_pos_examples = []
        for split in ['train', 'val', 'test']:
            pos_file = task_dir / split / "positive.txt"
            if pos_file.exists():
                all_pos_examples.extend(load_examples(pos_file))

        all_positives[task.id] = all_pos_examples
        console.print(f"  {task.id}: {len(all_pos_examples)} positive examples")

    console.print()

    # For each task, recreate negatives with hard negatives
    for task in config.tasks:
        console.print(f"[bold cyan]Task: {task.id}[/bold cyan]")
        task_dir = data_dir / task.id

        # Get positive examples from OTHER tasks
        other_tasks_positives = []
        for other_task_id, positives in all_positives.items():
            if other_task_id != task.id:
                other_tasks_positives.extend(positives)

        console.print(f"  Available hard negatives: {len(other_tasks_positives)}")

        # Process each split
        for split in ['train', 'val', 'test']:
            split_dir = task_dir / split
            neg_file = split_dir / "negative.txt"

            if not neg_file.exists():
                console.print(f"  [yellow]Skipping {split}: no negative file found[/yellow]")
                continue

            # Load existing negatives (easy negatives)
            easy_negatives = load_examples(neg_file)
            target_count = len(easy_negatives)

            # Calculate how many of each type we need
            num_hard = int(target_count * hard_negative_ratio)
            num_easy = target_count - num_hard

            # Sample hard negatives from other tasks' positives
            if len(other_tasks_positives) < num_hard:
                console.print(f"  [yellow]Warning: Not enough hard negatives available for {split}[/yellow]")
                hard_negatives = random.choices(other_tasks_positives, k=num_hard)
            else:
                hard_negatives = random.sample(other_tasks_positives, k=num_hard)

            # Sample easy negatives
            if len(easy_negatives) < num_easy:
                # If we don't have enough easy negatives, use what we have
                sampled_easy = easy_negatives
            else:
                sampled_easy = random.sample(easy_negatives, k=num_easy)

            # Combine and shuffle
            mixed_negatives = hard_negatives + sampled_easy
            random.shuffle(mixed_negatives)

            # Save back to file
            save_examples(neg_file, mixed_negatives)

            console.print(f"  {split}: {len(hard_negatives)} hard + {len(sampled_easy)} easy = {len(mixed_negatives)} total")

        console.print()

    console.print("[green]✓ Hard negatives created successfully![/green]\n")


def main():
    parser = argparse.ArgumentParser(
        description="Create hard negatives by mixing other tasks' positive examples"
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config/tasks.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/local',
        help='Root data directory'
    )

    parser.add_argument(
        '--hard-ratio',
        type=float,
        default=0.5,
        help='Proportion of negatives that should be hard (0.0-1.0)'
    )

    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    data_dir = Path(args.data_dir)

    create_hard_negatives(config, data_dir, args.hard_ratio)


if __name__ == "__main__":
    main()
