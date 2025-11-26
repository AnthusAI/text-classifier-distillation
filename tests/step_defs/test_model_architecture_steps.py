"""
Step definitions for model architecture BDD tests.
"""
import sys
from pathlib import Path
import torch
import pytest
from pytest_bdd import scenarios, given, when, then, parsers

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from transformers import MobileBertConfig
from training.model import MultiTaskMobileBERT, MultiTaskModelWrapper

# Load scenarios
scenarios('../features/model_architecture.feature')


# Fixtures

@pytest.fixture
def task_names_3():
    """Return 3 task names."""
    return ['task1', 'task2', 'task3']


# Step definitions

@given(parsers.parse('a list of {count:d} task names'), target_fixture='task_names')
def create_task_names(count):
    """Create list of task names."""
    return [f'task{i+1}' for i in range(count)]


@when('I create a MultiTaskMobileBERT model', target_fixture='model_wrapper')
def create_model(task_names):
    """Create the model."""
    config = MobileBertConfig.from_pretrained('google/mobilebert-uncased')
    wrapper = MultiTaskModelWrapper(config, task_names, device='cpu')
    return wrapper


@then('the model should have a shared MobileBERT encoder')
def check_shared_encoder(model_wrapper):
    """Verify shared encoder exists."""
    assert hasattr(model_wrapper.model, 'mobilebert')


@then(parsers.parse('the model should have {count:d} task-specific classification heads'))
def check_task_heads(model_wrapper, count):
    """Verify number of task heads."""
    assert hasattr(model_wrapper.model, 'task_classifiers')
    assert len(model_wrapper.model.task_classifiers) == count


@then('each head should output 2 classes (binary)')
def check_binary_output(model_wrapper):
    """Verify each head outputs 2 classes."""
    for classifier in model_wrapper.model.task_classifiers.values():
        # Check output dimension is 2
        assert classifier.out_features == 2


@given(parsers.parse('a multi-head model with {count:d} tasks'), target_fixture='model_with_tasks')
def model_with_n_tasks(count):
    """Create model with N tasks."""
    task_names = [f'task{i+1}' for i in range(count)]
    config = MobileBertConfig.from_pretrained('google/mobilebert-uncased')
    wrapper = MultiTaskModelWrapper(config, task_names, device='cpu')
    return wrapper


@given(parsers.parse('a batch of {size:d} text inputs'), target_fixture='batch_inputs')
def create_batch_inputs(size):
    """Create dummy batch inputs."""
    seq_length = 32
    input_ids = torch.randint(0, 30000, (size, seq_length))
    attention_mask = torch.ones(size, seq_length)
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask
    }


@when('I run a forward pass without specifying a task', target_fixture='all_task_outputs')
def forward_pass_all_tasks(model_with_tasks, batch_inputs):
    """Run forward pass for all tasks."""
    outputs = model_with_tasks.model(
        batch_inputs['input_ids'],
        batch_inputs['attention_mask']
    )
    return outputs


@then(parsers.parse('I should get logits for all {count:d} tasks'))
def check_all_task_logits(all_task_outputs, count):
    """Verify we got logits for all tasks."""
    assert 'logits' in all_task_outputs
    assert len(all_task_outputs['logits']) == count


@then(parsers.parse('each task should have logits of shape [{batch:d}, {classes:d}]'))
def check_logit_shape(all_task_outputs, batch, classes):
    """Verify logit shapes."""
    for task_name, logits in all_task_outputs['logits'].items():
        assert logits.shape == (batch, classes), f"Task {task_name} has wrong shape: {logits.shape}"


@when(parsers.parse('I run a forward pass for "{task_name}" only'), target_fixture='single_task_output')
def forward_pass_single_task(model_with_tasks, batch_inputs, task_name):
    """Run forward pass for single task."""
    outputs = model_with_tasks.model(
        batch_inputs['input_ids'],
        batch_inputs['attention_mask'],
        task_name=task_name
    )
    return outputs


@then(parsers.parse('I should get logits for "{task_name}"'))
def check_single_task_logits(single_task_output, task_name):
    """Verify we got logits for the specified task."""
    assert 'logits' in single_task_output
    assert task_name in single_task_output['logits']


@then(parsers.parse('the logits should have shape [{batch:d}, {classes:d}]'))
def check_single_task_shape(single_task_output, batch, classes):
    """Verify logit shape for single task."""
    logits = list(single_task_output['logits'].values())[0]
    assert logits.shape == (batch, classes)


@given(parsers.parse('a batch of {size:d} text inputs with labels'), target_fixture='batch_with_labels')
def create_batch_with_labels(size):
    """Create batch with labels."""
    seq_length = 32
    input_ids = torch.randint(0, 30000, (size, seq_length))
    attention_mask = torch.ones(size, seq_length)
    labels = torch.randint(0, 2, (size,))
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }


@when(parsers.parse('I run a forward pass for "{task_name}" with labels'), target_fixture='output_with_loss')
def forward_pass_with_loss(model_with_tasks, batch_with_labels, task_name):
    """Run forward pass with loss computation."""
    outputs = model_with_tasks.model(
        batch_with_labels['input_ids'],
        batch_with_labels['attention_mask'],
        task_name=task_name,
        labels=batch_with_labels['labels']
    )
    return outputs


@then('I should get a scalar loss value')
def check_scalar_loss(output_with_loss):
    """Verify loss is scalar."""
    assert 'loss' in output_with_loss
    assert output_with_loss['loss'] is not None
    assert output_with_loss['loss'].dim() == 0  # Scalar


@then('the loss should be greater than 0')
def check_positive_loss(output_with_loss):
    """Verify loss is positive."""
    assert output_with_loss['loss'].item() > 0


@when('I call the predict function', target_fixture='predictions')
def call_predict(model_with_tasks, batch_inputs):
    """Call predict function."""
    preds = model_with_tasks.model.predict(
        batch_inputs['input_ids'],
        batch_inputs['attention_mask']
    )
    return preds


@then(parsers.parse('I should get predictions for all {count:d} tasks'))
def check_all_task_predictions(predictions, count):
    """Verify predictions for all tasks."""
    assert len(predictions) == count


@then(parsers.parse('each task should have probabilities of shape [{batch:d}, {classes:d}]'))
def check_probability_shapes(predictions, batch, classes):
    """Verify probability shapes."""
    for task_name, preds in predictions.items():
        assert preds['probs'].shape == (batch, classes)


@then(parsers.parse('each task should have predictions of shape [{batch:d}]'))
def check_prediction_shapes(predictions, batch):
    """Verify prediction shapes."""
    for task_name, preds in predictions.items():
        assert preds['predictions'].shape == (batch,)


@then('predictions should be either 0 or 1')
def check_binary_predictions(predictions):
    """Verify predictions are binary."""
    for task_name, preds in predictions.items():
        pred_values = preds['predictions']
        assert torch.all((pred_values == 0) | (pred_values == 1))


@when('I count the model parameters', target_fixture='param_info')
def count_parameters(model_with_tasks):
    """Count model parameters."""
    total_params = sum(p.numel() for p in model_with_tasks.model.parameters())
    encoder_params = sum(p.numel() for p in model_with_tasks.model.mobilebert.parameters())
    head_params = sum(
        sum(p.numel() for p in classifier.parameters())
        for classifier in model_with_tasks.model.task_classifiers.values()
    )

    return {
        'total': total_params,
        'encoder': encoder_params,
        'heads': head_params
    }


@then('the encoder parameters should be shared across all tasks')
def check_shared_encoder_params(param_info):
    """Verify encoder parameters are shared."""
    # Encoder params should be the majority of params
    encoder_ratio = param_info['encoder'] / param_info['total']
    assert encoder_ratio > 0.95, f"Encoder only accounts for {encoder_ratio:.1%} of parameters"


@then('only the classification head parameters should be task-specific')
def check_task_specific_heads(param_info):
    """Verify heads are task-specific."""
    # Heads should be small compared to encoder
    head_ratio = param_info['heads'] / param_info['total']
    assert head_ratio < 0.05, f"Heads account for {head_ratio:.1%} of parameters (too much)"


@then('the total parameters should be approximately 24.6 million')
def check_total_params(param_info):
    """Verify total parameter count."""
    expected = 24_600_000
    actual = param_info['total']

    # Allow 5% tolerance
    tolerance = 0.05
    lower_bound = expected * (1 - tolerance)
    upper_bound = expected * (1 + tolerance)

    assert lower_bound <= actual <= upper_bound, (
        f"Parameter count {actual:,} not in expected range [{lower_bound:,}, {upper_bound:,}]"
    )
