"""
Pytest configuration and shared fixtures.
"""
import sys
from pathlib import Path
import pytest

# Add src to path for all tests
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import config classes
from config import Config


# Shared fixtures
@pytest.fixture
def config_path():
    """Return path to example config."""
    return Path(__file__).parent.parent / "config" / "tasks.yaml.example"


# Configure pytest-bdd
def pytest_bdd_step_error(request, feature, scenario, step, step_func, step_func_args, exception):
    """Custom error handling for BDD steps."""
    print(f"\nStep failed: {step.keyword} {step.name}")
    print(f"Feature: {feature.name}")
    print(f"Scenario: {scenario.name}")
