"""
SageMaker inference handler for multi-task text classifier.

This module implements the required functions for SageMaker inference:
- model_fn: Load the model
- input_fn: Parse input data
- predict_fn: Run inference
- output_fn: Format output
"""
import json
import os
import sys
import torch
from transformers import AutoTokenizer
from pathlib import Path

# Add parent directory to path to import model
sys.path.insert(0, os.path.dirname(__file__))

# Import model (will be included in the model package)
from train_model import MultiTaskModelWrapper


# Global variables
model_wrapper = None
tokenizer = None
device = None
task_names = None


def model_fn(model_dir):
    """
    Load the model and tokenizer from the model directory.

    This function is called once when the endpoint is created.

    Args:
        model_dir: Path to the directory containing model artifacts

    Returns:
        Dictionary containing model, tokenizer, and device
    """
    global model_wrapper, tokenizer, device, task_names

    print(f"Loading model from {model_dir}")

    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load task names
    with open(os.path.join(model_dir, 'task_names.json'), 'r') as f:
        task_names = json.load(f)
    print(f"Tasks: {task_names}")

    # Load model
    model_wrapper = MultiTaskModelWrapper.load_model(model_dir, device=str(device))

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    print("✓ Model and tokenizer loaded successfully")

    return {
        'model': model_wrapper,
        'tokenizer': tokenizer,
        'device': device,
        'task_names': task_names
    }


def input_fn(request_body, content_type='application/json'):
    """
    Parse input data from the request.

    Args:
        request_body: The request body (bytes or string)
        content_type: The content type of the request

    Returns:
        Parsed input data (single text or list of texts)
    """
    if content_type.startswith('application/json'):
        input_data = json.loads(request_body)

        # Handle different input formats
        if isinstance(input_data, dict):
            if 'text' in input_data:
                return [input_data['text']]
            elif 'texts' in input_data:
                return input_data['texts']
            elif 'instances' in input_data:
                # SageMaker batch transform format
                return [inst['text'] if isinstance(inst, dict) else inst
                       for inst in input_data['instances']]
            else:
                raise ValueError("Input must contain 'text', 'texts', or 'instances' field")
        elif isinstance(input_data, list):
            return input_data
        elif isinstance(input_data, str):
            return [input_data]
        else:
            raise ValueError("Invalid input format")
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data, model_dict):
    """
    Run inference on the input data.

    Args:
        input_data: List of texts to classify
        model_dict: Dictionary containing model, tokenizer, and device

    Returns:
        List of predictions (one dict per input text)
    """
    model_wrapper = model_dict['model']
    tokenizer = model_dict['tokenizer']
    device = model_dict['device']
    task_names = model_dict['task_names']

    # Tokenize inputs - MUST match training preprocessing exactly
    encoded = tokenizer(
        input_data,
        truncation=True,
        padding='max_length',  # FIXED: Must use 'max_length' not True to match training
        max_length=128,  # Match training max_length
        return_tensors='pt'
    )

    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)

    # Run inference for all tasks
    predictions = model_wrapper.model.predict(input_ids, attention_mask)

    # Format results
    # predictions is Dict[task_name -> {'probs': tensor, 'predictions': tensor}]

    results = []
    batch_size = input_ids.shape[0]

    for i in range(batch_size):
        result = {
            'text': input_data[i],
            'classifications': {}
        }

        for task_name, task_preds in predictions.items():
            probs = task_preds['probs'][i].cpu().numpy()
            pred_class = task_preds['predictions'][i].item()

            result['classifications'][task_name] = {
                'prediction': 'positive' if pred_class == 1 else 'negative',
                'confidence': float(probs[pred_class]),
                'scores': {
                    'negative': float(probs[0]),
                    'positive': float(probs[1])
                }
            }

        results.append(result)

    # Return single result if only one input
    return results[0] if len(results) == 1 else results


def output_fn(prediction, accept='application/json'):
    """
    Format the prediction output.

    Args:
        prediction: Prediction results
        accept: Accept header from request

    Returns:
        Formatted output (JSON string)
    """
    if accept == 'application/json':
        return json.dumps(prediction, indent=2)
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
