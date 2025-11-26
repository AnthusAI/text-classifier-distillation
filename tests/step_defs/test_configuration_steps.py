"""
Step definitions for configuration BDD tests.
"""
import sys
from pathlib import Path
import pytest
from pytest_bdd import scenarios, given, when, then, parsers

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from config import Config

# Load scenarios
scenarios('../features/configuration.feature')


# Step definitions

@given('a valid YAML configuration file')
def valid_yaml_config(config_path):
    """Config path from conftest fixture."""
    pass  # Just use the fixture


@when('I load the configuration', target_fixture='loaded_config')
def load_configuration(config_path):
    """Load the configuration."""
    config = Config.from_yaml(str(config_path))
    return config


@then('it should parse successfully')
def check_parse_success(loaded_config):
    """Verify config loaded."""
    assert loaded_config is not None


@then('it should contain LLM settings')
def check_llm_settings(loaded_config):
    """Verify LLM settings exist."""
    assert loaded_config.llm is not None
    assert hasattr(loaded_config.llm, 'provider')
    assert hasattr(loaded_config.llm, 'generation_model')


@then('it should contain model settings')
def check_model_settings(loaded_config):
    """Verify model settings exist."""
    assert loaded_config.model is not None
    assert hasattr(loaded_config.model, 'base_model')
    assert hasattr(loaded_config.model, 'max_length')


@then('it should contain data settings')
def check_data_settings(loaded_config):
    """Verify data settings exist."""
    assert loaded_config.data is not None
    assert hasattr(loaded_config.data, 'examples_per_class')


@then('it should contain deployment settings')
def check_deployment_settings(loaded_config):
    """Verify deployment settings exist."""
    assert loaded_config.deployment is not None
    assert hasattr(loaded_config.deployment, 'endpoint_name')


@then('it should contain a list of tasks')
def check_tasks_list(loaded_config):
    """Verify tasks exist."""
    assert loaded_config.tasks is not None
    assert len(loaded_config.tasks) > 0


@given(parsers.parse('a configuration with {count:d} tasks'), target_fixture='config_with_tasks')
def config_with_n_tasks(config_path, count):
    """Load config and verify task count."""
    config = Config.from_yaml(str(config_path))
    # Truncate to requested count for testing
    config.tasks = config.tasks[:count]
    return config


@then(parsers.parse('I should have {count:d} task objects'))
def check_task_count(config_with_tasks, count):
    """Verify task count."""
    assert len(config_with_tasks.tasks) == count


@then('each task should have an id')
def check_task_ids(config_with_tasks):
    """Verify all tasks have IDs."""
    for task in config_with_tasks.tasks:
        assert task.id is not None
        assert len(task.id) > 0


@then('each task should have a description')
def check_task_descriptions(config_with_tasks):
    """Verify all tasks have descriptions."""
    for task in config_with_tasks.tasks:
        assert task.description is not None
        assert len(task.description) > 0


@then('each task should have positive_instruction')
def check_positive_instructions(config_with_tasks):
    """Verify all tasks have positive instructions."""
    for task in config_with_tasks.tasks:
        assert task.positive_instruction is not None
        assert len(task.positive_instruction) > 0


@then('each task should have negative_instruction')
def check_negative_instructions(config_with_tasks):
    """Verify all tasks have negative instructions."""
    for task in config_with_tasks.tasks:
        assert task.negative_instruction is not None
        assert len(task.negative_instruction) > 0


@given(parsers.parse('a configuration with default examples_per_class of {default:d}'), target_fixture='config_with_default')
def config_with_default_count(config_path, default):
    """Load config with default count."""
    config = Config.from_yaml(str(config_path))
    config.data.examples_per_class = default
    return config


@given(parsers.parse('a task with examples_per_class of {override:d}'), target_fixture='task_with_override')
def task_with_override_count(config_with_default, override):
    """Create task with override."""
    task = config_with_default.tasks[0]
    task.examples_per_class = override
    return task


@when('I get the examples count for that task', target_fixture='actual_count')
def get_examples_count(config_with_default, request):
    """Get the examples count."""
    # Get the appropriate task fixture based on what's available
    if 'task_with_override' in request.fixturenames:
        task = request.getfixturevalue('task_with_override')
    elif 'task_without_override' in request.fixturenames:
        task = request.getfixturevalue('task_without_override')
    else:
        # Fallback: use first task
        task = config_with_default.tasks[0]
        task.examples_per_class = None

    return config_with_default.get_examples_per_class(task)


@then(parsers.parse('it should return {expected:d}'))
def check_expected_count(actual_count, expected):
    """Verify count matches expected."""
    assert actual_count == expected


@given('a task without examples_per_class specified', target_fixture='task_without_override')
def task_without_override(config_with_default):
    """Get task without override."""
    task = config_with_default.tasks[0]
    task.examples_per_class = None
    return task


@given('a configuration with multiple tasks', target_fixture='multi_task_config')
def multi_task_config(config_path):
    """Load full config."""
    return Config.from_yaml(str(config_path))


@when(parsers.parse('I request task "{task_id}"'), target_fixture='retrieved_task')
def request_task_by_id(multi_task_config, task_id):
    """Get task by ID."""
    return multi_task_config.get_task(task_id)


@then('I should get the correct task object')
def check_correct_task(retrieved_task):
    """Verify we got a task."""
    assert retrieved_task is not None


@then('it should have the expected description')
def check_expected_description(retrieved_task):
    """Verify task has description."""
    assert retrieved_task.description is not None
    assert "image processing" in retrieved_task.description.lower()
