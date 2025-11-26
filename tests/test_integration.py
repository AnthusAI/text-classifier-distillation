"""
Integration tests that verify components work together.
These don't require AWS or OpenAI keys.
"""
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import Config
from training.model import MultiTaskModelWrapper
from training.dataset import MultiTaskDataset


def test_config_to_model_integration():
    """Test that config can be used to create a model."""
    # Load config
    config_path = Path(__file__).parent.parent / "config" / "tasks.yaml.example"
    config = Config.from_yaml(str(config_path))

    # Extract task names
    task_names = [task.id for task in config.tasks]

    # Create model
    wrapper = MultiTaskModelWrapper(config.model.base_model, task_names, device='cpu')

    # Verify
    assert len(wrapper.task_names) == len(config.tasks)
    assert wrapper.device.type == 'cpu'

    print(f"✓ Config → Model integration works")
    print(f"  Tasks: {task_names}")
    print(f"  Params: {sum(p.numel() for p in wrapper.model.parameters()):,}")


def test_model_inference_pipeline():
    """Test complete inference pipeline."""
    # Create small model
    task_names = ['task1', 'task2', 'task3']
    wrapper = MultiTaskModelWrapper('google/mobilebert-uncased', task_names, device='cpu')

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained('google/mobilebert-uncased')

    # Prepare input
    texts = [
        "This is a test example",
        "Another test example here"
    ]

    # Tokenize
    encoded = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors='pt'
    )

    # Run inference
    predictions = wrapper.model.predict(
        encoded['input_ids'],
        encoded['attention_mask']
    )

    # Verify
    assert len(predictions) == 3  # 3 tasks
    for task_name in task_names:
        assert task_name in predictions
        assert predictions[task_name]['predictions'].shape == (2,)  # 2 texts
        assert predictions[task_name]['probs'].shape == (2, 2)  # 2 texts, 2 classes

    print(f"✓ End-to-end inference pipeline works")
    print(f"  Input texts: {len(texts)}")
    print(f"  Output tasks: {len(predictions)}")
    print(f"  Sample prediction: {predictions['task1']['predictions'].tolist()}")


def test_model_save_load_cycle():
    """Test that models can be saved and loaded."""
    import tempfile

    # Create model
    task_names = ['task1', 'task2']
    wrapper = MultiTaskModelWrapper('google/mobilebert-uncased', task_names, device='cpu')

    # Save to temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        wrapper.save_model(tmpdir)

        # Verify files exist
        assert (Path(tmpdir) / 'config.json').exists()
        assert (Path(tmpdir) / 'task_names.json').exists()
        # Check for either safetensors or pytorch_model.bin
        has_model = (Path(tmpdir) / 'model.safetensors').exists() or \
                   (Path(tmpdir) / 'pytorch_model.bin').exists()
        assert has_model, f"No model file found in {tmpdir}"

        # Load model
        loaded_wrapper = MultiTaskModelWrapper.load_model(tmpdir, device='cpu')

        # Verify
        assert loaded_wrapper.task_names == task_names
        assert len(loaded_wrapper.model.task_classifiers) == 2

    print(f"✓ Model save/load cycle works")
    print(f"  Saved and loaded {len(task_names)} tasks")


if __name__ == "__main__":
    print("="*60)
    print("Integration Tests")
    print("="*60)

    test_config_to_model_integration()
    print()

    test_model_inference_pipeline()
    print()

    test_model_save_load_cycle()
    print()

    print("="*60)
    print("✅ All integration tests passed!")
    print("="*60)
