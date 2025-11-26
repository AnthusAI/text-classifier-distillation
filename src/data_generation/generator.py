"""
LLM-based training data generation using LiteLLM.
"""
import json
import random
from typing import List, Tuple
from pathlib import Path
from tqdm import tqdm
from litellm import completion

from src.config import Config, Task


class DataGenerator:
    """Generate training examples using LLM."""

    def __init__(self, config: Config):
        self.config = config
        self.llm_config = config.llm

    def generate_examples(
        self,
        task: Task,
        is_positive: bool,
        num_examples: int,
        output_path: Path
    ) -> List[str]:
        """
        Generate training examples for a task.

        Args:
            task: Task configuration
            is_positive: Whether to generate positive or negative examples
            num_examples: Number of examples to generate
            output_path: Path to save generated examples

        Returns:
            List of generated example texts
        """
        instruction = task.positive_instruction if is_positive else task.negative_instruction
        label = "positive" if is_positive else "negative"

        print(f"\n{'='*60}")
        print(f"Generating {label} examples for: {task.id}")
        print(f"{'='*60}")

        # Load existing examples to avoid duplicates
        existing_examples = []
        if output_path.exists():
            existing_examples = self.load_examples(output_path)
            if existing_examples:
                print(f"  Found {len(existing_examples)} existing examples, will avoid duplicates")

        examples = existing_examples.copy()  # Start with existing
        batch_size = self.llm_config.batch_size  # Get from config
        num_batches = (num_examples + batch_size - 1) // batch_size

        print(f"  Generating in {num_batches} batches of ~{batch_size} examples each")

        with tqdm(total=num_examples, desc=f"Generating {label}") as pbar:
            # Update progress bar for existing examples
            if existing_examples:
                pbar.update(len(existing_examples))

            for batch_idx in range(num_batches):
                remaining = num_examples - len(examples)
                if remaining <= 0:
                    break

                current_batch_size = min(batch_size, remaining)

                # Vary target lengths for diversity
                target_lengths = self._get_target_lengths(current_batch_size)

                batch_examples = self._generate_batch(
                    instruction=instruction,
                    task_description=task.description,
                    is_positive=is_positive,
                    num_examples=current_batch_size,
                    target_lengths=target_lengths,
                    existing_examples=examples  # Pass accumulated examples
                )

                examples.extend(batch_examples)
                pbar.update(len(batch_examples))

                # Save incrementally
                self._save_examples(examples, output_path)

        print(f"✅ Generated {len(examples)} {label} examples")
        print(f"📁 Saved to: {output_path}")

        return examples

    def _get_target_lengths(self, num_examples: int) -> List[Tuple[int, int]]:
        """
        Generate diverse target length ranges for examples.

        Returns list of (min, max) tuples for each example.
        """
        min_length, max_length = self.config.data.length_range

        # Create a distribution of target lengths
        length_ranges = []
        for _ in range(num_examples):
            # Pick a random range within the overall range
            # Favor variety by using different segments
            segment_size = (max_length - min_length) // 3
            segment = random.randint(0, 2)

            range_min = min_length + (segment * segment_size)
            range_max = min(range_min + segment_size + 20, max_length)

            length_ranges.append((range_min, range_max))

        return length_ranges

    def _generate_batch(
        self,
        instruction: str,
        task_description: str,
        is_positive: bool,
        num_examples: int,
        target_lengths: List[Tuple[int, int]],
        existing_examples: List[str] = None
    ) -> List[str]:
        """Generate a batch of examples using LLM."""
        label = "match" if is_positive else "NOT match"

        # Sample existing examples to show the LLM (avoid duplicates)
        existing_sample = []
        if existing_examples:
            import random
            sample_size = min(20, len(existing_examples))
            existing_sample = random.sample(existing_examples, sample_size)

        # Create length guidance
        length_guidance = []
        for min_len, max_len in target_lengths:
            if min_len < 40:
                length_guidance.append("very brief")
            elif min_len < 70:
                length_guidance.append("short")
            elif min_len < 100:
                length_guidance.append("medium")
            else:
                length_guidance.append("longer")

        length_counts = {}
        for lg in length_guidance:
            length_counts[lg] = length_counts.get(lg, 0) + 1

        length_str = ", ".join(f"{count} {length}" for length, count in length_counts.items())

        # Create more explicit length guidance
        length_details = []
        for category, count in length_counts.items():
            if category == "very brief":
                length_details.append(f"{count} very brief (20-40 characters)")
            elif category == "short":
                length_details.append(f"{count} short (40-70 characters)")
            elif category == "medium":
                length_details.append(f"{count} medium (70-100 characters)")
            else:
                length_details.append(f"{count} longer (100-128 characters)")

        length_detail_str = ", ".join(length_details)

        # Build existing examples section
        existing_section = ""
        if existing_sample:
            existing_list = "\n".join(f"  - {ex}" for ex in existing_sample)
            existing_section = f"""
IMPORTANT - Avoid duplicates:
Here are some examples already generated. Do NOT duplicate these or create very similar variations:
{existing_list}

Generate NEW, DIVERSE examples that are clearly different from the above.
"""

        prompt = f"""Generate {num_examples} text examples that {label} this criteria:
"{task_description}"

Instructions:
{instruction}

{existing_section}
Requirements:
- Generate EXACTLY {num_examples} examples
- Vary the lengths as follows: {length_detail_str}
- Make each example natural and realistic
- Ensure diverse phrasing and content
- Return ONLY a JSON array of strings, nothing else
- No explanations, just the JSON array

Example format:
["example 1 text here", "example 2 text here", ...]"""

        try:
            response = completion(
                model=self.llm_config.generation_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.llm_config.temperature,
                max_tokens=self.llm_config.max_tokens * num_examples,
            )

            content = response.choices[0].message.content.strip()

            # Extract JSON if wrapped in markdown code blocks
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1]) if len(lines) > 2 else content
                content = content.replace("```json", "").replace("```", "").strip()

            # Parse JSON
            examples = json.loads(content)

            # Validate and filter
            valid_examples = []
            for ex in examples:
                if isinstance(ex, str) and len(ex.strip()) > 0:
                    # Check length constraint
                    if len(ex) <= self.config.model.max_length:
                        valid_examples.append(ex.strip())

            return valid_examples[:num_examples]

        except Exception as e:
            print(f"⚠️  Warning: Batch generation failed: {e}")
            # Return empty list, will retry in next iteration
            return []

    def _save_examples(self, examples: List[str], output_path: Path):
        """Save examples to plain text file (one per line)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            for example in examples:
                f.write(example + "\n")

    def load_examples(self, file_path: Path) -> List[str]:
        """Load examples from plain text file (one per line)."""
        examples = []
        if file_path.exists():
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:  # Skip empty lines
                        examples.append(line)
        return examples
