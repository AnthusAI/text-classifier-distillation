"""
Training script for SageMaker Training Jobs.

This script can run both locally and on SageMaker.
"""
import os
import json
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path

from model import MultiTaskModelWrapper
from dataset import create_dataloaders


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()

    # Hyperparameters
    parser.add_argument('--base_model', type=str, default='google/mobilebert-uncased')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--validation_split', type=float, default=0.1)
    parser.add_argument('--test_split', type=float, default=0.1)
    parser.add_argument('--early_stopping_patience', type=int, default=3,
                       help='Number of epochs with no improvement before stopping')
    parser.add_argument('--early_stopping_threshold', type=float, default=0.001,
                       help='Minimum delta for measuring improvement')

    # Task configuration
    parser.add_argument('--task_names', type=str, required=True,
                       help='Comma-separated list of task IDs')

    # SageMaker directories
    parser.add_argument('--model_dir', type=str, default=os.environ.get('SM_MODEL_DIR', './model'))
    parser.add_argument('--train_dir', type=str, default=os.environ.get('SM_CHANNEL_TRAINING', './data'))
    parser.add_argument('--output_dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR', './output'))

    return parser.parse_args()


def train_epoch(model, train_loader, optimizer, scheduler, device):
    """Train for one epoch."""
    model.model.train()
    total_loss = 0
    num_batches = 0

    progress_bar = tqdm(train_loader, desc="Training")

    for batch in progress_bar:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        task_names = batch['task_name']

        # Since we have mixed tasks in a batch, we need to compute loss per task
        # For simplicity, we'll group by task
        unique_tasks = set(task_names)
        batch_loss = 0

        for task_name in unique_tasks:
            # Get indices for this task
            task_indices = [i for i, t in enumerate(task_names) if t == task_name]

            if len(task_indices) == 0:
                continue

            # Convert list to tensor for indexing
            task_idx_tensor = torch.tensor(task_indices, device=device)
            task_input_ids = input_ids[task_idx_tensor]
            task_attention_mask = attention_mask[task_idx_tensor]
            task_labels = labels[task_idx_tensor]

            # Forward pass
            outputs = model.model(
                input_ids=task_input_ids,
                attention_mask=task_attention_mask,
                task_name=task_name,
                labels=task_labels
            )

            batch_loss += outputs['loss']

        # Backward pass
        if batch_loss > 0:
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += batch_loss.item()
            num_batches += 1

            progress_bar.set_postfix({'loss': batch_loss.item()})

    return total_loss / num_batches if num_batches > 0 else 0


def evaluate(model, eval_loader, device, task_names):
    """Evaluate model on validation/test set."""
    model.model.eval()
    total_loss = 0
    num_batches = 0

    # Per-task metrics
    task_predictions = {task: [] for task in task_names}
    all_task_labels = {task: [] for task in task_names}

    progress_bar = tqdm(eval_loader, desc="Evaluating")

    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            batch_task_names = batch['task_name']

            unique_tasks = set(batch_task_names)

            for task_name in unique_tasks:
                task_indices = [i for i, t in enumerate(batch_task_names) if t == task_name]

                if len(task_indices) == 0:
                    continue

                # Convert list to tensor for indexing
                task_idx_tensor = torch.tensor(task_indices, device=device)
                task_input_ids = input_ids[task_idx_tensor]
                task_attention_mask = attention_mask[task_idx_tensor]
                task_labels_tensor = labels[task_idx_tensor]

                outputs = model.model(
                    input_ids=task_input_ids,
                    attention_mask=task_attention_mask,
                    task_name=task_name,
                    labels=task_labels_tensor
                )

                total_loss += outputs['loss'].item()
                num_batches += 1

                # Get predictions
                logits = outputs['logits'][task_name]
                predictions = torch.argmax(logits, dim=1)

                task_predictions[task_name].extend(predictions.cpu().numpy())
                all_task_labels[task_name].extend(task_labels_tensor.cpu().numpy())

    # Compute per-task metrics
    metrics = {}
    for task_name in task_names:
        if len(all_task_labels[task_name]) > 0:
            accuracy = accuracy_score(all_task_labels[task_name], task_predictions[task_name])
            metrics[task_name] = {
                'accuracy': accuracy,
                'num_examples': len(all_task_labels[task_name])
            }

    # Overall metrics
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    avg_accuracy = np.mean([m['accuracy'] for m in metrics.values()])

    return {
        'loss': avg_loss,
        'accuracy': avg_accuracy,
        'task_metrics': metrics
    }


def main():
    """Main training function."""
    args = parse_args()

    # Parse task names
    task_names = [t.strip() for t in args.task_names.split(',')]

    print("\n" + "=" * 60)
    print("Multi-Task Classifier Training")
    print("=" * 60)
    print(f"\nTasks: {', '.join(task_names)}")
    print(f"Epochs: {args.num_epochs} | Batch: {args.batch_size} | LR: {args.learning_rate}")

    # Load tokenizer
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # Create dataloaders
    print(f"\nLoading data from: {args.train_dir}")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.train_dir,
        task_names=task_names,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        test_split=args.test_split
    )

    # Check data balance
    print(f"\n[DATA BALANCE CHECK]")
    import sys
    for split_name, loader in [('train', train_loader), ('val', val_loader), ('test', test_loader)]:
        task_label_counts = {}
        for task in task_names:
            task_label_counts[task] = {'positive': 0, 'negative': 0}

        for batch in loader:
            labels = batch['label']
            task_names_batch = batch['task_name']
            for i, task in enumerate(task_names_batch):
                label = labels[i].item()
                if label == 1:
                    task_label_counts[task]['positive'] += 1
                else:
                    task_label_counts[task]['negative'] += 1

        print(f"\n  {split_name.upper()} set:")
        for task, counts in task_label_counts.items():
            pos = counts['positive']
            neg = counts['negative']
            total = pos + neg
            pos_pct = 100 * pos / total if total > 0 else 0
            print(f"    {task}: pos={pos}, neg={neg} ({pos_pct:.1f}% positive)")
    sys.stdout.flush()

    # Initialize model
    print(f"\nInitializing model...")
    model = MultiTaskModelWrapper(args.base_model, task_names)

    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    num_training_steps = len(train_loader) * args.num_epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )

    # Training loop
    print("\n" + "─" * 60)
    print("Training")
    print("─" * 60)

    best_val_accuracy = 0
    training_history = []
    epochs_without_improvement = 0

    for epoch in range(args.num_epochs):
        print(f"\n{'─'*60}")
        print(f"Epoch {epoch + 1}/{args.num_epochs}")
        print(f"{'─'*60}")
        import sys
        sys.stdout.flush()

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, model.device)

        # Validate
        val_metrics = evaluate(model, val_loader, model.device, task_names)

        print(f"\nTrain Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.3f}")

        # Per-task metrics (simplified)
        for task_name, metrics in val_metrics['task_metrics'].items():
            print(f"  {task_name}: {metrics['accuracy']:.3f}")
        sys.stdout.flush()

        training_history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'task_metrics': val_metrics['task_metrics']
        })

        # Check for improvement and early stopping
        if val_metrics['accuracy'] > best_val_accuracy + args.early_stopping_threshold:
            best_val_accuracy = val_metrics['accuracy']
            epochs_without_improvement = 0
            print(f"  ✓ New best accuracy: {best_val_accuracy:.3f}")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement} epoch(s)")

            if epochs_without_improvement >= args.early_stopping_patience:
                print(f"\n  Early stopping triggered after {epoch + 1} epochs")
                print(f"  Best validation accuracy: {best_val_accuracy:.3f}")
                break

        sys.stdout.flush()

    # Save final model
    print("\n" + "─" * 60)
    print("Saving Model")
    print("─" * 60)

    model.save_model(args.model_dir)

    # Also save tokenizer
    tokenizer.save_pretrained(args.model_dir)

    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)

    # Final evaluation on test set
    print("\n" + "─" * 60)
    print("Test Evaluation")
    print("─" * 60)

    test_metrics = evaluate(model, test_loader, model.device, task_names)

    print(f"\nTest Loss: {test_metrics['loss']:.4f} | Test Acc: {test_metrics['accuracy']:.3f}")
    for task_name, metrics in test_metrics['task_metrics'].items():
        print(f"  {task_name}: {metrics['accuracy']:.3f}")

    # Save test results
    test_results = {
        'test_loss': test_metrics['loss'],
        'test_accuracy': test_metrics['accuracy'],
        'task_metrics': test_metrics['task_metrics'],
        'best_val_accuracy': best_val_accuracy
    }

    results_path = os.path.join(args.output_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\nTraining complete")
    print(f"Model: {args.model_dir}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
