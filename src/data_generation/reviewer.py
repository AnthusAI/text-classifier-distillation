"""
LLM-based review and correction of generated training data.
"""
import json
from typing import List, Dict, Tuple
from pathlib import Path
from litellm import completion

from src.config import Config, Task


class DataReviewer:
    """Review and correct generated training examples using LLM."""

    def __init__(self, config: Config):
        self.config = config
        self.llm_config = config.llm

    def review_examples(
        self,
        task: Task,
        positive_file: Path,
        negative_file: Path
    ) -> Dict[str, int]:
        """
        Review both positive and negative examples and suggest corrections.

        Uses file-based editing paradigm where LLM sees the file content
        and suggests specific line edits.

        Returns:
            Statistics about corrections made
        """
        print(f"\n{'='*60}")
        print(f"🔍 Reviewing examples for: {task.id}")
        print(f"{'='*60}")

        stats = {
            'positive_corrections': 0,
            'negative_corrections': 0,
            'positive_deletions': 0,
            'negative_deletions': 0
        }

        # Review positive examples
        print("\nReviewing positive examples...")
        pos_corrections = self._review_file(task, positive_file, is_positive=True)
        stats['positive_corrections'] = len(pos_corrections)

        if pos_corrections:
            self._apply_corrections(positive_file, pos_corrections)
            print(f"✓ Applied {len(pos_corrections)} corrections to positive examples")

        # Review negative examples
        print("\nReviewing negative examples...")
        neg_corrections = self._review_file(task, negative_file, is_positive=False)
        stats['negative_corrections'] = len(neg_corrections)

        if neg_corrections:
            self._apply_corrections(negative_file, neg_corrections)
            print(f"✓ Applied {len(neg_corrections)} corrections to negative examples")

        total_corrections = stats['positive_corrections'] + stats['negative_corrections']
        print(f"\n✅ Review complete: {total_corrections} total corrections")

        return stats

    def _review_file(
        self,
        task: Task,
        file_path: Path,
        is_positive: bool
    ) -> List[Dict]:
        """
        Review a single file and return suggested corrections.

        Returns list of corrections:
        [
            {"line": 1, "action": "replace", "new_text": "corrected text"},
            {"line": 5, "action": "delete"},
        ]
        """
        # Load examples (plain text, one per line)
        examples = []
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(line)

        if not examples:
            return []

        # Sample for review (don't review all if too many)
        sample_size = min(100, len(examples))
        sample_indices = list(range(len(examples)))
        if len(examples) > sample_size:
            import random
            sample_indices = sorted(random.sample(range(len(examples)), sample_size))

        sampled_examples = [examples[i] for i in sample_indices]

        # Create numbered list for LLM
        example_list = "\n".join(
            f"{i+1}. {ex}" for i, ex in enumerate(sampled_examples)
        )

        label = "positive" if is_positive else "negative"
        instruction = task.positive_instruction if is_positive else task.negative_instruction

        prompt = f"""Review these {label} examples for the classification task:
"{task.description}"

These examples should {'' if is_positive else 'NOT '}match the criteria.

Generation instructions were:
{instruction}

Examples to review:
{example_list}

Your task:
1. Identify examples that are CLEARLY mislabeled or don't match the instructions
2. Only suggest corrections for obvious errors (don't nitpick)
3. If an example is borderline, leave it as-is

Respond with JSON in this format:
{{
  "corrections": [
    {{"line": 1, "action": "replace", "new_text": "corrected text", "reason": "why"}},
    {{"line": 5, "action": "delete", "reason": "why"}}
  ]
}}

If no corrections needed, return: {{"corrections": []}}
"""

        try:
            response = completion(
                model=self.llm_config.review_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,  # Lower temperature for more consistent review
                max_tokens=2000,
            )

            content = response.choices[0].message.content.strip()

            # Extract JSON if wrapped in markdown
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1]) if len(lines) > 2 else content
                content = content.replace("```json", "").replace("```", "").strip()

            result = json.loads(content)
            corrections = result.get('corrections', [])

            # Map sample indices back to actual indices
            mapped_corrections = []
            for corr in corrections:
                sample_line = corr['line'] - 1  # Convert to 0-indexed
                if 0 <= sample_line < len(sample_indices):
                    actual_line = sample_indices[sample_line]
                    corr['line'] = actual_line + 1  # Back to 1-indexed
                    mapped_corrections.append(corr)

            return mapped_corrections

        except Exception as e:
            print(f"⚠️  Warning: Review failed: {e}")
            return []

    def _apply_corrections(self, file_path: Path, corrections: List[Dict]):
        """Apply corrections to a file."""
        # Load all examples (plain text, one per line)
        examples = []
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    examples.append(line)

        # Apply corrections (process in reverse order to maintain line numbers)
        corrections_sorted = sorted(corrections, key=lambda x: x['line'], reverse=True)

        for corr in corrections_sorted:
            line_idx = corr['line'] - 1  # Convert to 0-indexed

            if 0 <= line_idx < len(examples):
                if corr['action'] == 'delete':
                    examples.pop(line_idx)
                elif corr['action'] == 'replace':
                    examples[line_idx] = corr['new_text']

        # Save corrected examples (plain text, one per line)
        with open(file_path, 'w') as f:
            for example in examples:
                f.write(example + "\n")
