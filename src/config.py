"""
Configuration management for multi-task text classifier.
"""
import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv


@dataclass
class LLMConfig:
    """LLM configuration for data generation."""
    provider: str
    generation_model: str
    review_model: str
    temperature: float = 0.7
    max_tokens: int = 150  # Per example
    batch_size: int = 20   # Examples per LLM call


@dataclass
class ModelConfig:
    """Model architecture and training configuration."""
    base_model: str
    max_length: int
    batch_size: int
    num_epochs: int
    learning_rate: float
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001


@dataclass
class DataConfig:
    """Data generation and storage configuration."""
    examples_per_class: int
    s3_bucket: Optional[str]
    s3_prefix: str
    length_range: List[int]
    validation_split: float = 0.1
    test_split: float = 0.1


@dataclass
class DeploymentConfig:
    """Deployment configuration for SageMaker."""
    endpoint_name: str
    memory_mb: int
    max_concurrency: int
    training_instance_type: str
    training_instance_count: int


@dataclass
class Task:
    """Individual classification task configuration."""
    id: str
    description: str
    positive_instruction: str
    negative_instruction: str
    examples_per_class: Optional[int] = None


@dataclass
class Config:
    """Main configuration object."""
    llm: LLMConfig
    model: ModelConfig
    data: DataConfig
    deployment: DeploymentConfig
    tasks: List[Task]

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """Load configuration from YAML file."""
        # Load environment variables
        load_dotenv()

        # Load YAML
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Parse sections
        llm = LLMConfig(**config_dict['llm'])
        model = ModelConfig(**config_dict['model'])
        data = DataConfig(**config_dict['data'])
        deployment = DeploymentConfig(**config_dict['deployment'])

        # Parse tasks
        tasks = [Task(**task_dict) for task_dict in config_dict['tasks']]

        return cls(
            llm=llm,
            model=model,
            data=data,
            deployment=deployment,
            tasks=tasks
        )

    def get_task(self, task_id: str) -> Optional[Task]:
        """Get a specific task by ID."""
        for task in self.tasks:
            if task.id == task_id:
                return task
        return None

    def get_examples_per_class(self, task: Task) -> int:
        """Get the number of examples per class for a task."""
        return task.examples_per_class or self.data.examples_per_class

    def get_openai_api_key(self) -> str:
        """Get OpenAI API key from environment."""
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment. "
                "Please set it in .env file or environment variables."
            )
        return api_key

    def get_aws_region(self) -> str:
        """Get AWS region from environment or default."""
        return os.getenv('AWS_REGION', 'us-east-1')

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'llm': self.llm.__dict__,
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'deployment': self.deployment.__dict__,
            'tasks': [task.__dict__ for task in self.tasks]
        }
