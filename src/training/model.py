"""
Multi-task MobileBERT model with task-specific classification heads.
"""
import torch
import torch.nn as nn
from transformers import MobileBertModel, MobileBertPreTrainedModel
from typing import Dict, List, Optional


class MultiTaskMobileBERT(MobileBertPreTrainedModel):
    """
    MobileBERT with multiple binary classification heads.

    Architecture:
        Input Text → MobileBERT Encoder (shared) → [CLS] token → Task-specific heads

    Each task gets its own 2-class classification head for binary decisions.
    """

    def __init__(self, config, task_names: List[str]):
        super().__init__(config)

        self.task_names = task_names
        self.num_tasks = len(task_names)

        # Shared encoder
        self.mobilebert = MobileBertModel(config)

        # Dropout
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        # Task-specific classification heads
        # Each head: hidden_size -> 2 (binary classification)
        self.task_classifiers = nn.ModuleDict({
            task_name: nn.Linear(config.hidden_size, 2)
            for task_name in task_names
        })

        # Initialize weights
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task_name: Optional[str] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict:
        """
        Forward pass.

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            task_name: If provided, only compute output for this task
            labels: If provided, compute loss [batch_size]

        Returns:
            Dictionary with:
                - logits: Dict[task_name -> logits] or single tensor if task_name provided
                - loss: Scalar loss if labels provided
                - hidden_state: [CLS] representation
        """
        # Get encoder output
        outputs = self.mobilebert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Get [CLS] token representation
        pooled_output = outputs.pooler_output  # [batch_size, hidden_size]
        pooled_output = self.dropout(pooled_output)

        # Compute logits for task(s)
        if task_name is not None:
            # Single task
            logits = self.task_classifiers[task_name](pooled_output)
            logits_dict = {task_name: logits}
        else:
            # All tasks
            logits_dict = {
                name: classifier(pooled_output)
                for name, classifier in self.task_classifiers.items()
            }

        # Compute loss if labels provided
        loss = None
        if labels is not None and task_name is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits_dict[task_name], labels)

        return {
            'logits': logits_dict,
            'loss': loss,
            'hidden_state': pooled_output
        }

    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Get predictions for all tasks.

        Returns:
            Dictionary mapping task_name to:
                - probs: [batch_size, 2] class probabilities
                - predictions: [batch_size] predicted class (0 or 1)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)

            results = {}
            for task_name, logits in outputs['logits'].items():
                probs = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(probs, dim=-1)

                results[task_name] = {
                    'probs': probs,
                    'predictions': predictions
                }

            return results


class MultiTaskModelWrapper:
    """
    Wrapper for multi-task model that handles training and inference.
    """

    def __init__(self, config, task_names: List[str], device: str = None):
        """
        Initialize the wrapper.

        Args:
            config: Model configuration (from transformers)
            task_names: List of task IDs
            device: Device to use (cuda/cpu/mps)
        """
        from transformers import MobileBertConfig

        # Load config if string provided
        if isinstance(config, str):
            bert_config = MobileBertConfig.from_pretrained(config)
        else:
            bert_config = config

        self.task_names = task_names
        self.model = MultiTaskMobileBERT(bert_config, task_names)

        # Determine device
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'

        self.device = torch.device(device)
        self.model.to(self.device)

        print(f"✓ Model initialized with {len(task_names)} tasks")
        print(f"✓ Device: {device}")
        print(f"✓ Tasks: {', '.join(task_names)}")

    def save_model(self, output_dir: str):
        """Save model for SageMaker deployment."""
        import os
        os.makedirs(output_dir, exist_ok=True)

        # Save model weights and config
        self.model.save_pretrained(output_dir)

        # Save task names for inference
        import json
        with open(os.path.join(output_dir, 'task_names.json'), 'w') as f:
            json.dump(self.task_names, f)

        print(f"✓ Model saved to {output_dir}")

    @classmethod
    def load_model(cls, model_dir: str, device: str = None):
        """Load model from directory."""
        import json
        from transformers import MobileBertConfig

        # Load task names
        with open(f"{model_dir}/task_names.json", 'r') as f:
            task_names = json.load(f)

        # Load config
        config = MobileBertConfig.from_pretrained(model_dir)

        # Create model with task names
        model = MultiTaskMobileBERT.from_pretrained(model_dir, config=config, task_names=task_names)

        # Determine device
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'

        device_obj = torch.device(device)
        model.to(device_obj)

        # Create wrapper manually
        wrapper = object.__new__(cls)
        wrapper.task_names = task_names
        wrapper.model = model
        wrapper.device = device_obj

        print(f"✓ Model loaded from {model_dir}")
        return wrapper

    def get_model(self):
        """Get the underlying model."""
        return self.model
