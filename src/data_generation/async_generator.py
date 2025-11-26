"""
Async LLM-based training data generation using LiteLLM.

This module provides parallel, idempotent data generation that can:
- Generate multiple tasks simultaneously
- Resume from partial data
- Handle interruptions gracefully
"""
import json
import random
import asyncio
from typing import List, Tuple
from pathlib import Path
from litellm import acompletion
from rich.console import Console
from rich.progress import Progress, TaskID

from src.config import Config, Task

console = Console()


class AsyncDataGenerator:
    """Generate training examples using async LLM calls."""

    def __init__(self, config: Config):
        self.config = config
        self.llm_config = config.llm

    async def generate_all_tasks_parallel(self, tasks: List[Task], data_dir: Path):
        """
        Generate data for all tasks in parallel.

        This is idempotent - checks existing files and only generates what's missing.
        """
        console.print("\n[bold magenta2]Data Generation (Parallel)[/bold magenta2]")
        console.print("[dim]" + "─" * 60 + "[/dim]\n")

        # Build list of all generation jobs (task × label)
        jobs = []
        for task in tasks:
            target_count = self.config.get_examples_per_class(task)
            task_dir = data_dir / task.id
            task_dir.mkdir(parents=True, exist_ok=True)

            jobs.append({
                'task': task,
                'is_positive': True,
                'target_count': target_count,
                'output_file': task_dir / 'positive.txt'
            })
            jobs.append({
                'task': task,
                'is_positive': False,
                'target_count': target_count,
                'output_file': task_dir / 'negative.txt'
            })

        # Check current status
        console.print("[cyan]Checking existing data...[/cyan]")
        jobs_needed = []
        for job in jobs:
            current_count = self._count_examples(job['output_file'])
            if current_count < job['target_count']:
                missing = job['target_count'] - current_count
                job['missing'] = missing
                job['current_count'] = current_count
                jobs_needed.append(job)
                label = "positive" if job['is_positive'] else "negative"
                console.print(
                    f"  {job['task'].id}/{label}: {current_count}/{job['target_count']} "
                    f"[yellow](need {missing} more)[/yellow]"
                )
            else:
                label = "positive" if job['is_positive'] else "negative"
                console.print(
                    f"  {job['task'].id}/{label}: {current_count}/{job['target_count']} "
                    f"[green]✓[/green]"
                )

        if not jobs_needed:
            console.print("\n[green]✓ All data files are complete![/green]")
            return

        console.print(f"\n[cyan]Generating {len(jobs_needed)} incomplete files in parallel...[/cyan]\n")

        # Generate all jobs in parallel
        tasks_coro = [
            self._generate_to_target_async(
                job['task'],
                job['is_positive'],
                job['target_count'],
                job['output_file']
            )
            for job in jobs_needed
        ]

        await asyncio.gather(*tasks_coro)

        console.print("\n[green]✓ Data generation complete![/green]")

    async def _generate_to_target_async(
        self,
        task: Task,
        is_positive: bool,
        target_count: int,
        output_file: Path
    ):
        """Generate examples until target count is reached (idempotent)."""
        label = "positive" if is_positive else "negative"
        task_label = f"{task.id}/{label}"

        # Load existing examples
        examples = self._load_examples(output_file)
        current_count = len(examples)

        if current_count >= target_count:
            return  # Already complete

        missing = target_count - current_count
        batch_size = self.llm_config.batch_size

        console.print(f"[cyan]→[/cyan] {task_label}: Generating {missing} examples...")

        # Generate in batches
        while len(examples) < target_count:
            remaining = target_count - len(examples)
            current_batch_size = min(batch_size, remaining)

            target_lengths = self._get_target_lengths(current_batch_size)

            batch = await self._generate_batch_async(
                task=task,
                is_positive=is_positive,
                num_examples=current_batch_size,
                target_lengths=target_lengths,
                existing_examples=examples
            )

            if batch:
                examples.extend(batch)
                # Save incrementally
                self._save_examples(examples, output_file)

                console.print(
                    f"  {task_label}: {len(examples)}/{target_count} "
                    f"[dim](+{len(batch)})[/dim]"
                )

        console.print(f"[green]✓[/green] {task_label}: Complete ({len(examples)}/{target_count})")

    async def _generate_batch_async(
        self,
        task: Task,
        is_positive: bool,
        num_examples: int,
        target_lengths: List[Tuple[int, int]],
        existing_examples: List[str]
    ) -> List[str]:
        """Generate a batch of examples using async LLM call."""
        instruction = task.positive_instruction if is_positive else task.negative_instruction
        label = "match" if is_positive else "NOT match"

        # Sample existing to avoid duplicates
        existing_sample = []
        if existing_examples:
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
"{task.description}"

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
            response = await acompletion(
                model=self.llm_config.generation_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.llm_config.temperature,
                max_tokens=self.llm_config.max_tokens * num_examples,
            )

            content = response.choices[0].message.content.strip()

            # Extract JSON if wrapped in markdown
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
                    if len(ex) <= self.config.model.max_length:
                        valid_examples.append(ex.strip())

            return valid_examples[:num_examples]

        except Exception as e:
            console.print(f"[yellow]  Warning: Batch failed for {task.id}: {e}[/yellow]")
            return []

    def _get_target_lengths(self, num_examples: int) -> List[Tuple[int, int]]:
        """Generate diverse target length ranges for examples."""
        min_length, max_length = self.config.data.length_range

        length_ranges = []
        for _ in range(num_examples):
            segment_size = (max_length - min_length) // 3
            segment = random.randint(0, 2)

            range_min = min_length + (segment * segment_size)
            range_max = min(range_min + segment_size + 20, max_length)

            length_ranges.append((range_min, range_max))

        return length_ranges

    def _count_examples(self, file_path: Path) -> int:
        """Count examples in a file."""
        if not file_path.exists():
            return 0
        with open(file_path, 'r') as f:
            return sum(1 for line in f if line.strip())

    def _load_examples(self, file_path: Path) -> List[str]:
        """Load examples from file."""
        examples = []
        if file_path.exists():
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        examples.append(line)
        return examples

    def _save_examples(self, examples: List[str], output_path: Path):
        """Save examples to file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            for example in examples:
                f.write(example + "\n")
