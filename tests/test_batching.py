"""
Test to verify batching works correctly.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import Config


def test_batching_calculation():
    """Verify batching math for 1000 examples."""
    config_path = Path(__file__).parent.parent / "config" / "tasks.yaml.example"
    config = Config.from_yaml(str(config_path))

    batch_size = config.llm.batch_size
    num_examples = 1000

    num_batches = (num_examples + batch_size - 1) // batch_size
    max_tokens_per_call = config.llm.max_tokens * batch_size

    print(f"Batching Configuration:")
    print(f"  Total examples: {num_examples}")
    print(f"  Batch size: {batch_size}")
    print(f"  Number of batches: {num_batches}")
    print(f"  Max tokens per call: {max_tokens_per_call}")
    print(f"  Tokens per example: ~{config.llm.max_tokens}")
    
    # Verify reasonable values
    assert batch_size == 20, "Batch size should be 20"
    assert num_batches == 50, "Should be 50 batches for 1000 examples"
    assert max_tokens_per_call == 3000, "Should request 3000 tokens per call"
    
    print(f"\n✅ Batching is correct!")
    print(f"   {num_examples} examples = {num_batches} API calls")


if __name__ == "__main__":
    test_batching_calculation()
