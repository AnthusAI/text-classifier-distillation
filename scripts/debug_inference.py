#!/usr/bin/env python3
"""
Debug script to test local inference and verify the model works correctly.

This tests the model locally before deploying to SageMaker, helping isolate
whether issues are in the model itself or the deployment environment.
"""
import sys
import torch
from pathlib import Path
from transformers import AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from training.model import MultiTaskModelWrapper


def test_local_inference():
    """Test model inference locally."""
    model_dir = Path("output/model")  # Point to extracted model.tar.gz

    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        print("Extract model.tar.gz first: tar -xzf output/model.tar.gz -C output/")
        return

    print(f"Loading model from {model_dir}...")

    # Load model and tokenizer
    wrapper = MultiTaskModelWrapper.load_model(str(model_dir), device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    # Test texts covering different tasks
    texts = [
        "How do I resize an image?",           # Should be: image_processing
        "I can't log into my new account",     # Should be: new_account
        "The server returns 500 errors",       # Should be: technical_error
        "URGENT: Need this fixed now!",        # Should be: urgent_request
        "What is the weather like today?"      # Should be: negative for all
    ]

    print(f"\n{'Text':<40} | {'Task':<25} | {'Pred':<8} | {'Conf':<6}")
    print("=" * 95)

    wrapper.model.eval()

    for text in texts:
        # TEST: Use strict padding to match training
        inputs = tokenizer(
            text,
            max_length=128,
            padding="max_length",  # CRITICAL: Match training exactly
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = wrapper.model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask']
            )

        print(f"\n{text:<40}")
        for task, logits in outputs['logits'].items():
            probs = torch.softmax(logits, dim=-1)
            pred_idx = torch.argmax(probs).item()
            pred_label = "POS" if pred_idx == 1 else "NEG"
            confidence = probs[0][pred_idx].item()

            # Highlight if high confidence positive
            marker = "⚠️" if pred_idx == 1 and confidence > 0.9 else "  "

            print(f"{marker} {'':40} | {task:<25} | {pred_label:<8} | {confidence:.3f}")


if __name__ == "__main__":
    test_local_inference()
