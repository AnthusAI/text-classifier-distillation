"""
Validation and statistics for generated training data.
"""
import json
import numpy as np
from typing import Dict, List
from pathlib import Path
from collections import Counter

from src.config import Config, Task


class DataValidator:
    """Validate generated training data and compute statistics."""

    def __init__(self, config: Config):
        self.config = config

    def validate_and_analyze(
        self,
        task: Task,
        positive_file: Path,
        negative_file: Path
    ) -> Dict:
        """
        Validate data and compute statistics.

        Returns:
            Dictionary with validation results and statistics
        """
        print(f"\n{'='*60}")
        print(f"✓ Validating data for: {task.id}")
        print(f"{'='*60}")

        # Load examples
        positive_examples = self._load_examples(positive_file)
        negative_examples = self._load_examples(negative_file)

        target_count = self.config.get_examples_per_class(task)

        results = {
            'task_id': task.id,
            'positive_count': len(positive_examples),
            'negative_count': len(negative_examples),
            'target_count': target_count,
            'validation_passed': True,
            'errors': []
        }

        # Validation 1: Check counts
        if len(positive_examples) < target_count * 0.95:  # Allow 5% tolerance
            results['validation_passed'] = False
            results['errors'].append(
                f"Insufficient positive examples: {len(positive_examples)}/{target_count}"
            )

        if len(negative_examples) < target_count * 0.95:
            results['validation_passed'] = False
            results['errors'].append(
                f"Insufficient negative examples: {len(negative_examples)}/{target_count}"
            )

        # Validation 2: Check for empty strings
        empty_positive = sum(1 for ex in positive_examples if not ex.strip())
        empty_negative = sum(1 for ex in negative_examples if not ex.strip())

        if empty_positive > 0:
            results['validation_passed'] = False
            results['errors'].append(f"Found {empty_positive} empty positive examples")

        if empty_negative > 0:
            results['validation_passed'] = False
            results['errors'].append(f"Found {empty_negative} empty negative examples")

        # Validation 3: Check max length
        max_length = self.config.model.max_length
        too_long_positive = sum(1 for ex in positive_examples if len(ex) > max_length)
        too_long_negative = sum(1 for ex in negative_examples if len(ex) > max_length)

        if too_long_positive > 0:
            results['errors'].append(
                f"Warning: {too_long_positive} positive examples exceed max_length"
            )

        if too_long_negative > 0:
            results['errors'].append(
                f"Warning: {too_long_negative} negative examples exceed max_length"
            )

        # Compute length statistics
        results['positive_length_stats'] = self._compute_length_stats(positive_examples)
        results['negative_length_stats'] = self._compute_length_stats(negative_examples)

        # Print results
        print(f"\n📊 Validation Results:")
        print(f"  ✓ Positive examples: {len(positive_examples)}/{target_count}")
        print(f"  ✓ Negative examples: {len(negative_examples)}/{target_count}")

        if results['errors']:
            print(f"\n⚠️  Issues found:")
            for error in results['errors']:
                print(f"    - {error}")

        # Print length distributions
        print(f"\n📏 Length Distribution (Positive):")
        self._print_length_stats(results['positive_length_stats'])

        print(f"\n📏 Length Distribution (Negative):")
        self._print_length_stats(results['negative_length_stats'])

        status = "✅ PASSED" if results['validation_passed'] else "❌ FAILED"
        print(f"\n{status}")

        return results

    def _load_examples(self, file_path: Path) -> List[str]:
        """Load examples from plain text file (one per line)."""
        examples = []
        if file_path.exists():
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        examples.append(line)
        return examples

    def _compute_length_stats(self, examples: List[str]) -> Dict:
        """Compute length statistics for examples."""
        if not examples:
            return {}

        lengths = [len(ex) for ex in examples]

        # Create histogram bins
        bins = [0, 30, 60, 90, 120, float('inf')]
        bin_labels = ['0-30', '31-60', '61-90', '91-120', '120+']
        hist = {label: 0 for label in bin_labels}

        for length in lengths:
            for i, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
                if low <= length < high or (i == len(bins) - 2 and length >= low):
                    hist[bin_labels[i]] += 1
                    break

        return {
            'count': len(lengths),
            'min': int(np.min(lengths)),
            'max': int(np.max(lengths)),
            'mean': float(np.mean(lengths)),
            'median': float(np.median(lengths)),
            'std': float(np.std(lengths)),
            'histogram': hist
        }

    def _print_length_stats(self, stats: Dict):
        """Pretty print length statistics."""
        if not stats:
            print("    No data")
            return

        print(f"    Mean: {stats['mean']:.1f} chars")
        print(f"    Median: {stats['median']:.1f} chars")
        print(f"    Range: {stats['min']}-{stats['max']} chars")
        print(f"    Std Dev: {stats['std']:.1f}")

        print(f"\n    Distribution:")
        max_count = max(stats['histogram'].values())
        for label, count in stats['histogram'].items():
            pct = (count / stats['count']) * 100
            bar_length = int((count / max_count) * 30) if max_count > 0 else 0
            bar = '█' * bar_length
            print(f"      {label:>8}: {bar:<30} {count:4d} ({pct:5.1f}%)")
