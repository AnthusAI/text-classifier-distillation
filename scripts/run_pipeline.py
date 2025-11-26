#!/usr/bin/env python3
"""
Main pipeline orchestration script for multi-task text classifier.

This script handles the complete end-to-end pipeline:
1. Data generation with LLM
2. Data review and validation
3. Upload to S3
4. SageMaker training job
5. Model deployment
6. Endpoint testing

Usage:
  python scripts/run_pipeline.py [OPTIONS] 2>&1 | tee pipeline.log

  ALWAYS use pipeline.log as the output file for consistent monitoring.
"""
import argparse
import sys
import os
from pathlib import Path
import time
import subprocess
import json
import tarfile
import shutil
import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import boto3
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from config import Config
from data_generation.generator import DataGenerator
from data_generation.async_generator import AsyncDataGenerator
from data_generation.reviewer import DataReviewer
from data_generation.validator import DataValidator

console = Console()


class Pipeline:
    """Main pipeline orchestrator."""

    def __init__(self, config_path: str, args):
        self.config = Config.from_yaml(config_path)
        self.args = args

        # Timing tracking
        self.start_time = time.time()
        self.stage_times = {}

        # AWS clients
        self.s3_client = boto3.client('s3', region_name=self.config.get_aws_region())
        self.sagemaker_client = boto3.client('sagemaker', region_name=self.config.get_aws_region())
        self.logs_client = boto3.client('logs', region_name=self.config.get_aws_region())

        # Paths
        self.project_root = Path(__file__).parent.parent
        self.data_dir = self.project_root / "data"
        self.output_dir = self.project_root / "output"

        # S3 bucket (create if needed)
        self.s3_bucket = self.config.data.s3_bucket or self._create_s3_bucket()

        # Training metrics (loaded from training job)
        self.training_metrics = None

        console.print("\n")
        console.print(Panel.fit(
            f"[bold magenta2]Multi-Task Text Classifier Pipeline[/bold magenta2]\n\n"
            f"[dim]Config:[/dim] {config_path}\n"
            f"[dim]Bucket:[/dim] {self.s3_bucket}\n"
            f"[dim]Tasks:[/dim] {', '.join([t.id for t in self.config.tasks])}",
            border_style="magenta2"
        ))
        console.print()

    def _print_stage(self, stage_num: int, title: str):
        """Print elegant stage header."""
        console.print(f"\n[bold magenta2]Stage {stage_num}:[/bold magenta2] [white]{title}[/white]")
        console.print("[dim]" + "─" * 60 + "[/dim]\n")

    def _track_stage_time(self, stage_name: str, start_time: float):
        """Track and store stage execution time."""
        elapsed = time.time() - start_time
        self.stage_times[stage_name] = elapsed

    def _create_s3_bucket(self) -> str:
        """Create S3 bucket if it doesn't exist."""
        import uuid
        region = self.config.get_aws_region()
        bucket_name = f"multi-task-classifier-{uuid.uuid4().hex[:8]}"

        try:
            if region == 'us-east-1':
                self.s3_client.create_bucket(Bucket=bucket_name)
            else:
                self.s3_client.create_bucket(
                    Bucket=bucket_name,
                    CreateBucketConfiguration={'LocationConstraint': region}
                )
            console.print(f"✓ Created S3 bucket: {bucket_name}")
            return bucket_name
        except Exception as e:
            console.print(f"[red]Error creating S3 bucket: {e}[/red]")
            raise

    def run(self):
        """Run the complete pipeline."""
        try:
            # Test-only mode: skip to testing
            if getattr(self.args, 'test_only', False):
                console.print("[yellow]Running in test-only mode[/yellow]\n")
                self.test_endpoint()
                return

            # Stage 1: Data Generation (unless skipped)
            if not self.args.skip_data_generation:
                stage_start = time.time()
                self.generate_data()
                self._track_stage_time('data_generation', stage_start)
            else:
                console.print("[yellow]⊘ Skipping data generation[/yellow]")

            # Exit if data-only mode
            if self.args.data_generation_only:
                console.print("\n[green]✓ Data generation complete![/green]")
                return

            # Stage 2: Upload data to S3
            stage_start = time.time()
            self.upload_data_to_s3()
            self._track_stage_time('upload_data', stage_start)

            # Stage 3: Prepare training code
            stage_start = time.time()
            self.prepare_training_code()
            self._track_stage_time('prepare_code', stage_start)

            # Stage 4: Run SageMaker training
            stage_start = time.time()
            training_job_name = self.run_sagemaker_training()
            self._track_stage_time('training', stage_start)

            # Stage 5: Package model for inference
            stage_start = time.time()
            model_s3_uri = self.package_model_for_inference(training_job_name)
            self._track_stage_time('package_model', stage_start)

            # Stage 6: Deploy endpoint
            stage_start = time.time()
            self.deploy_endpoint(model_s3_uri)
            self._track_stage_time('deployment', stage_start)

            # Stage 7: Test endpoint
            stage_start = time.time()
            test_results = self.test_endpoint()
            self._track_stage_time('testing', stage_start)

            # Print final summary with timing
            self._print_final_summary(test_results)

        except KeyboardInterrupt:
            console.print("\n[yellow]Pipeline interrupted by user[/yellow]")
            sys.exit(1)
        except Exception as e:
            console.print(f"\n[red]Pipeline failed: {e}[/red]")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def _ensure_count(self, generator, task, file_path, is_positive, target_count, max_retries=3):
        """
        Ensure a file has at least target_count examples.
        If short, regenerate the missing amount.
        """
        examples = generator.load_examples(file_path)
        current_count = len(examples)

        if current_count >= target_count:
            return  # Already have enough

        missing = target_count - current_count
        label = "positive" if is_positive else "negative"

        console.print(f"[yellow]⚠️  Only {current_count}/{target_count} {label} examples. Generating {missing} more...[/yellow]")

        # Load existing examples to append
        for retry in range(max_retries):
            # Generate missing examples into temp file
            temp_file = file_path.parent / f"temp_{label}.txt"
            generator.generate_examples(task, is_positive, missing, temp_file)

            # Load new examples
            new_examples = generator.load_examples(temp_file)

            # Append to existing file
            with open(file_path, 'a') as f:
                for ex in new_examples:
                    f.write(ex + "\n")

            # Remove temp file
            temp_file.unlink()

            # Check if we have enough now
            examples = generator.load_examples(file_path)
            current_count = len(examples)

            if current_count >= target_count:
                console.print(f"[green]✓ Now have {current_count} {label} examples[/green]")
                return

            # Still short, calculate new missing amount
            missing = target_count - current_count
            console.print(f"[yellow]Still need {missing} more {label} examples (retry {retry + 1}/{max_retries})[/yellow]")

        console.print(f"[red]⚠️  Failed to reach target after {max_retries} retries. Have {current_count}/{target_count}[/red]")

    def generate_data(self):
        """Generate training data using LLM (async, parallel, idempotent)."""
        console.print("\n" + "="*60)
        console.print("[bold]Stage 1: Data Generation[/bold]")
        console.print("="*60)

        # Filter tasks if specific task requested
        tasks = self.config.tasks
        if self.args.regenerate_task:
            tasks = [t for t in tasks if t.id == self.args.regenerate_task]
            if not tasks:
                console.print(f"[red]Task '{self.args.regenerate_task}' not found[/red]")
                sys.exit(1)

        # Use async generator for parallel, idempotent generation
        import asyncio
        async_generator = AsyncDataGenerator(self.config)
        asyncio.run(async_generator.generate_all_tasks_parallel(tasks, self.data_dir))

        # Review examples (still sequential as it's fast)
        console.print("\n[cyan]🔍 LLM Review Pass[/cyan]")
        reviewer = DataReviewer(self.config)
        validator = DataValidator(self.config)

        for task in tasks:
            task_dir = self.data_dir / task.id
            pos_file = task_dir / "positive.txt"
            neg_file = task_dir / "negative.txt"

            console.print(f"\n[cyan]Reviewing:[/cyan] {task.id}")
            reviewer.review_examples(task, pos_file, neg_file)

            # Validate
            results = validator.validate_and_analyze(task, pos_file, neg_file)
            if not results['validation_passed']:
                console.print(f"[red]Validation failed for task: {task.id}[/red]")
                if not self.args.continue_on_validation_error:
                    sys.exit(1)

        # Split data into train/val/test
        self._split_data()

        # Create hard negatives (mix other tasks' positives as negatives)
        self._create_hard_negatives()

        console.print("\n[green]✓ Data generation complete![/green]")

    def _split_data(self):
        """Split data into train/val/test sets."""
        console.print("\n[cyan]Splitting data into train/val/test...[/cyan]")

        import random

        val_split = self.config.data.validation_split
        test_split = self.config.data.test_split

        for task in self.config.tasks:
            task_dir = self.data_dir / task.id

            # Check if splits already exist
            train_dir = task_dir / 'train'
            if train_dir.exists() and (train_dir / 'positive.txt').exists():
                console.print(f"  {task.id}: Splits already exist, skipping")
                continue

            for label in ['positive', 'negative']:
                root_file = task_dir / f"{label}.txt"

                # Check if root file exists
                if not root_file.exists():
                    console.print(f"  [yellow]Warning: {root_file} does not exist, skipping[/yellow]")
                    continue

                # Load all examples
                examples = []
                with open(root_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            examples.append(line)

                # Shuffle
                random.shuffle(examples)

                # Split
                n = len(examples)
                n_test = int(n * test_split)
                n_val = int(n * val_split)
                n_train = n - n_test - n_val

                test_examples = examples[:n_test]
                val_examples = examples[n_test:n_test + n_val]
                train_examples = examples[n_test + n_val:]

                # Save splits
                for split, split_examples in [
                    ('test', test_examples),
                    ('val', val_examples),
                    ('train', train_examples)
                ]:
                    split_dir = task_dir / split
                    split_dir.mkdir(exist_ok=True)

                    with open(split_dir / f"{label}.txt", 'w') as f:
                        for ex in split_examples:
                            f.write(ex + '\n')

                console.print(
                    f"  {task.id}/{label}: "
                    f"train={n_train}, val={n_val}, test={n_test}"
                )

                # KEEP the original file - it's the source of truth
                # Users can delete data/ to regenerate from scratch

    def _create_hard_negatives(self, hard_negative_ratio: float = 0.5):
        """
        Create hard negatives by mixing other tasks' positive examples as negatives.

        This is CRITICAL for multi-task learning to prevent the model from learning
        shortcuts based on text format rather than semantic content.
        """
        console.print("\n[bold magenta2]Creating Hard Negatives[/bold magenta2]")
        console.print("[dim]" + "─" * 60 + "[/dim]\n")

        # Load all positive examples for all tasks
        all_positives = {}

        console.print("[cyan]Loading positive examples from all tasks...[/cyan]")
        for task in self.config.tasks:
            task_dir = self.data_dir / task.id
            all_pos_examples = []

            for split in ['train', 'val', 'test']:
                pos_file = task_dir / split / "positive.txt"
                if pos_file.exists():
                    with open(pos_file, 'r') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                all_pos_examples.append(line)

            all_positives[task.id] = all_pos_examples
            console.print(f"  {task.id}: {len(all_pos_examples)} positive examples")

        console.print()

        # For each task, recreate negatives with hard negatives
        for task in self.config.tasks:
            console.print(f"[bold cyan]Task: {task.id}[/bold cyan]")
            task_dir = self.data_dir / task.id

            # Get positive examples from OTHER tasks
            other_tasks_positives = []
            for other_task_id, positives in all_positives.items():
                if other_task_id != task.id:
                    other_tasks_positives.extend(positives)

            console.print(f"  Available hard negatives: {len(other_tasks_positives)}")

            # Process each split
            for split in ['train', 'val', 'test']:
                split_dir = task_dir / split
                neg_file = split_dir / "negative.txt"

                if not neg_file.exists():
                    continue

                # Load existing negatives (easy negatives)
                easy_negatives = []
                with open(neg_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            easy_negatives.append(line)

                target_count = len(easy_negatives)

                # Calculate how many of each type we need
                num_hard = int(target_count * hard_negative_ratio)
                num_easy = target_count - num_hard

                # Sample hard negatives from other tasks' positives
                if len(other_tasks_positives) < num_hard:
                    hard_negatives = random.choices(other_tasks_positives, k=num_hard)
                else:
                    hard_negatives = random.sample(other_tasks_positives, k=num_hard)

                # Sample easy negatives
                if len(easy_negatives) < num_easy:
                    sampled_easy = easy_negatives
                else:
                    sampled_easy = random.sample(easy_negatives, k=num_easy)

                # Combine and shuffle
                mixed_negatives = hard_negatives + sampled_easy
                random.shuffle(mixed_negatives)

                # Save back to file
                with open(neg_file, 'w') as f:
                    for example in mixed_negatives:
                        f.write(example + '\n')

                console.print(f"  {split}: {len(hard_negatives)} hard + {len(sampled_easy)} easy = {len(mixed_negatives)} total")

            console.print()

        console.print("[green]✓ Hard negatives created![/green]")

    def upload_data_to_s3(self):
        """Upload training data to S3."""
        self._print_stage(1, "Upload Data to S3")

        s3_prefix = self.config.data.s3_prefix
        file_count = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[dim]{task.description}[/dim]"),
            console=console
        ) as progress:
            task = progress.add_task("Uploading data files...", total=None)

            for task_config in self.config.tasks:
                task_dir = self.data_dir / task_config.id
                for split in ['train', 'val', 'test']:
                    split_dir = task_dir / split
                    for file_path in split_dir.glob("*.txt"):
                        s3_key = f"{s3_prefix}/{task_config.id}/{split}/{file_path.name}"
                        self.s3_client.upload_file(str(file_path), self.s3_bucket, s3_key)
                        file_count += 1

        console.print(f"[magenta2]→[/magenta2] Uploaded {file_count} files to [dim]s3://{self.s3_bucket}/{s3_prefix}[/dim]")

    def prepare_training_code(self):
        """Prepare training code for SageMaker."""
        self._print_stage(2, "Prepare Training Code")

        # Create sourcedir.tar.gz with training code
        source_dir = self.output_dir / "training_source"
        source_dir.mkdir(parents=True, exist_ok=True)

        # Copy training files
        training_src = self.project_root / "src" / "training"
        for file in training_src.glob("*.py"):
            shutil.copy(file, source_dir / file.name)

        # Create requirements.txt for training
        requirements_content = """transformers==4.36.0
torch==2.3.0
tqdm==4.66.1
"""
        with open(source_dir / "requirements.txt", 'w') as f:
            f.write(requirements_content)

        # Create tarball
        tarball_path = self.output_dir / "sourcedir.tar.gz"
        with tarfile.open(tarball_path, "w:gz") as tar:
            tar.add(source_dir, arcname=".")

        # Upload to S3 with timestamp to avoid caching issues
        import time as time_module
        timestamp = int(time_module.time())
        s3_key = f"training-code/sourcedir-{timestamp}.tar.gz"
        self.s3_client.upload_file(
            str(tarball_path),
            self.s3_bucket,
            s3_key
        )

        self.training_code_s3_uri = f"s3://{self.s3_bucket}/{s3_key}"
        console.print(f"[magenta2]→[/magenta2] Training package ready at [dim]{self.training_code_s3_uri}[/dim]")

    def run_sagemaker_training(self) -> str:
        """Run SageMaker training job and stream logs."""
        self._print_stage(3, "SageMaker Training")

        import time as time_module
        from datetime import datetime, timedelta

        # Check for existing completed training job (idempotency)
        training_job_file = self.output_dir / ".training_job"

        if not getattr(self.args, 'force_training', False) and training_job_file.exists():
            console.print("[dim]Checking for existing training job...[/dim]")
            try:
                # Read saved training job name
                saved_job_name = training_job_file.read_text().strip()

                # Verify it's still valid and completed
                response = self.sagemaker_client.describe_training_job(
                    TrainingJobName=saved_job_name
                )

                if response['TrainingJobStatus'] == 'Completed':
                    console.print(f"[green]✓ Found existing completed training job:[/green] [dim]{saved_job_name}[/dim]")
                    console.print(f"[yellow]Skipping training and using existing model[/yellow]")
                    console.print(f"[dim]  (Use --force-training to train a new model)[/dim]\n")
                    return saved_job_name
                else:
                    console.print(f"[dim]Saved job is {response['TrainingJobStatus']}, will create new one[/dim]")
            except Exception as e:
                console.print(f"[dim]Could not verify saved job: {e}[/dim]")
        elif getattr(self.args, 'force_training', False):
            console.print("[yellow]Forcing new training run (--force-training)[/yellow]")

        # Create training job name
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        job_name = f"multi-task-classifier-{timestamp}"

        # Prepare task names
        task_names = ",".join([t.id for t in self.config.tasks])

        # Training job parameters
        training_params = {
            'TrainingJobName': job_name,
            'RoleArn': self._get_sagemaker_role(),
            'AlgorithmSpecification': {
                'TrainingImage': self._get_training_image(),
                'TrainingInputMode': 'File',
            },
            'InputDataConfig': [
                {
                    'ChannelName': 'training',
                    'DataSource': {
                        'S3DataSource': {
                            'S3DataType': 'S3Prefix',
                            'S3Uri': f"s3://{self.s3_bucket}/{self.config.data.s3_prefix}",
                            'S3DataDistributionType': 'FullyReplicated',
                        }
                    },
                }
            ],
            'OutputDataConfig': {
                'S3OutputPath': f"s3://{self.s3_bucket}/training-output"
            },
            'ResourceConfig': {
                'InstanceType': self.config.deployment.training_instance_type,
                'InstanceCount': self.config.deployment.training_instance_count,
                'VolumeSizeInGB': 30,
            },
            'StoppingCondition': {
                'MaxRuntimeInSeconds': 3600 * 3  # 3 hours max
            },
            'HyperParameters': {
                'base_model': self.config.model.base_model,
                'max_length': str(self.config.model.max_length),
                'batch_size': str(self.config.model.batch_size),
                'num_epochs': str(self.config.model.num_epochs),
                'learning_rate': str(self.config.model.learning_rate),
                'weight_decay': str(self.config.model.weight_decay),
                'warmup_ratio': str(self.config.model.warmup_ratio),
                'task_names': task_names,
                'sagemaker_program': 'train.py',
                'sagemaker_submit_directory': self.training_code_s3_uri,
            }
        }

        # Start training job
        console.print(f"[magenta2]→[/magenta2] Training job: [dim]{job_name}[/dim]")
        self.sagemaker_client.create_training_job(**training_params)

        # Stream logs
        console.print(f"[dim]Streaming logs...[/dim]\n")
        self._stream_training_logs(job_name)

        # Save training job name for idempotency
        training_job_file = self.output_dir / ".training_job"
        training_job_file.write_text(job_name)
        console.print(f"[dim]Saved training job to {training_job_file}[/dim]\n")

        return job_name

    def _get_sagemaker_role(self) -> str:
        """Get or create SageMaker execution role."""
        iam = boto3.client('iam')
        role_name = 'SageMakerExecutionRole-MultiTaskClassifier'

        # S3 access policy for our buckets
        s3_policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Action": [
                        "s3:GetObject",
                        "s3:PutObject",
                        "s3:DeleteObject",
                        "s3:ListBucket"
                    ],
                    "Resource": [
                        "arn:aws:s3:::multi-task-classifier-*",
                        "arn:aws:s3:::multi-task-classifier-*/*"
                    ]
                }
            ]
        }

        try:
            response = iam.get_role(RoleName=role_name)

            # Update S3 policy on existing role
            try:
                iam.put_role_policy(
                    RoleName=role_name,
                    PolicyName='S3Access',
                    PolicyDocument=json.dumps(s3_policy)
                )
                console.print("[cyan]Updated S3 permissions on existing role[/cyan]")
            except Exception as e:
                console.print(f"[yellow]Warning: Could not update role policy: {e}[/yellow]")

            return response['Role']['Arn']
        except iam.exceptions.NoSuchEntityException:
            # Create role
            trust_policy = {
                "Version": "2012-10-17",
                "Statement": [{
                    "Effect": "Allow",
                    "Principal": {"Service": "sagemaker.amazonaws.com"},
                    "Action": "sts:AssumeRole"
                }]
            }

            response = iam.create_role(
                RoleName=role_name,
                AssumeRolePolicyDocument=json.dumps(trust_policy)
            )

            # Attach managed policy
            iam.attach_role_policy(
                RoleName=role_name,
                PolicyArn='arn:aws:iam::aws:policy/AmazonSageMakerFullAccess'
            )

            # Add inline policy for S3 access (already defined above)
            iam.put_role_policy(
                RoleName=role_name,
                PolicyName='S3Access',
                PolicyDocument=json.dumps(s3_policy)
            )

            time.sleep(10)  # Wait for role to propagate

            return response['Role']['Arn']

    def _get_training_image(self) -> str:
        """Get PyTorch training container image URI."""
        region = self.config.get_aws_region()
        # Use GPU container for faster training
        return f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.3.0-gpu-py311"

    def _stream_training_logs(self, job_name: str):
        """Stream CloudWatch logs from training job."""

        log_group = '/aws/sagemaker/TrainingJobs'
        log_stream = None

        # Wait for log stream to be created and get actual name
        max_wait = 300  # 5 minutes
        wait_time = 0

        while wait_time < max_wait:
            try:
                response = self.logs_client.describe_log_streams(
                    logGroupName=log_group,
                    logStreamNamePrefix=job_name
                )

                if response['logStreams']:
                    log_stream = response['logStreams'][0]['logStreamName']
                    console.print(f"[dim]Connected to logs[/dim]\n")
                    break

                time.sleep(10)
                wait_time += 10

            except self.logs_client.exceptions.ResourceNotFoundException:
                time.sleep(10)
                wait_time += 10

        if not log_stream:
            console.print("[yellow]Could not connect to logs[/yellow]")
            return

        # Stream logs
        next_token = None
        last_status = None
        max_iterations = 3600  # 5 hours max (5 seconds per iteration)
        iterations = 0

        while iterations < max_iterations:
            iterations += 1

            # Check job status FIRST - this must not fail
            try:
                response = self.sagemaker_client.describe_training_job(
                    TrainingJobName=job_name
                )
                status = response['TrainingJobStatus']
            except Exception as e:
                console.print(f"[yellow]Warning: Could not get training status: {e}[/yellow]")
                time.sleep(10)
                continue

            # Print status changes
            if status != last_status:
                console.print(f"[magenta2]→[/magenta2] Status: [dim]{status}[/dim]")
                last_status = status

            # Check if training is complete - EXIT IMMEDIATELY
            if status in ['Completed', 'Failed', 'Stopped']:
                if status == 'Failed':
                    failure_reason = response.get('FailureReason', 'Unknown')
                    console.print(f"\n[red]Training failed: {failure_reason}[/red]")
                    sys.exit(1)
                elif status == 'Stopped':
                    console.print("\n[yellow]Training stopped[/yellow]")
                    sys.exit(1)
                else:
                    console.print(f"\n[green]✓ Training completed successfully[/green]")
                break

            # Try to get logs (optional - don't let this block progress)
            try:
                kwargs = {
                    'logGroupName': log_group,
                    'logStreamName': log_stream,
                    'startFromHead': True
                }

                if next_token:
                    kwargs['nextToken'] = next_token

                log_response = self.logs_client.get_log_events(**kwargs)

                for event in log_response['events']:
                    message = event['message'].rstrip()
                    console.print(message)

                next_token = log_response.get('nextForwardToken')

            except Exception as e:
                # Log errors but don't block - we rely on status polling
                if iterations % 12 == 0:  # Every minute
                    console.print(f"[dim]Log streaming issue: {str(e)[:50]}[/dim]")

            time.sleep(5)

        if iterations >= max_iterations:
            console.print("[red]Training monitoring timed out after 5 hours[/red]")
            sys.exit(1)

    def package_model_for_inference(self, training_job_name: str) -> str:
        """Package trained model for SageMaker inference."""
        self._print_stage(4, "Package Model for Inference")

        # Download model artifacts from training job
        response = self.sagemaker_client.describe_training_job(
            TrainingJobName=training_job_name
        )

        model_artifacts_s3_uri = response['ModelArtifacts']['S3ModelArtifacts']
        console.print(f"Model artifacts: {model_artifacts_s3_uri}")

        # Download model.tar.gz
        import urllib.parse
        parsed = urllib.parse.urlparse(model_artifacts_s3_uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip('/')

        model_tar_path = self.output_dir / "model.tar.gz"
        self.s3_client.download_file(bucket, key, str(model_tar_path))

        # Extract model
        model_dir = self.output_dir / "model"
        model_dir.mkdir(exist_ok=True)

        with tarfile.open(model_tar_path, 'r:gz') as tar:
            tar.extractall(model_dir)

        # Download output.tar.gz which contains training metrics
        # output.tar.gz is in the same directory as model.tar.gz
        output_tar_key = key.replace('model.tar.gz', 'output.tar.gz')
        output_tar_path = self.output_dir / "output.tar.gz"

        try:
            self.s3_client.download_file(bucket, output_tar_key, str(output_tar_path))

            # Extract output artifacts
            with tarfile.open(output_tar_path, 'r:gz') as tar:
                tar.extractall(self.output_dir)

            # Now check for test_results.json
            test_results_path = self.output_dir / "test_results.json"
        except Exception as e:
            console.print(f"[yellow]Warning: Could not download output artifacts: {e}[/yellow]")
            test_results_path = None

        # Extract training metrics if available
        if test_results_path and test_results_path.exists():
            with open(test_results_path, 'r') as f:
                test_results = json.load(f)

            # Convert to format expected by test script
            # test_results has: {test_accuracy, task_metrics: {task_id: {accuracy}}}
            training_metrics = {}
            for task_id, task_data in test_results.get('task_metrics', {}).items():
                training_metrics[task_id] = {
                    'accuracy': task_data['accuracy'] * 100  # Convert to percentage
                }

            # Save to output for test script
            self.training_metrics = training_metrics
            metrics_file = self.output_dir / "training_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(training_metrics, f, indent=2)

            console.print(f"[cyan]→ Extracted training metrics[/cyan]")
        else:
            console.print(f"[yellow]Warning: test_results.json not found in model artifacts[/yellow]")

        # Add inference code
        inference_code_dir = model_dir / "code"
        inference_code_dir.mkdir(exist_ok=True)

        # Copy inference.py
        shutil.copy(
            self.project_root / "src" / "inference" / "inference.py",
            inference_code_dir / "inference.py"
        )

        # Copy training model.py as train_model.py for inference
        shutil.copy(
            self.project_root / "src" / "training" / "model.py",
            inference_code_dir / "train_model.py"
        )

        # Copy requirements.txt
        shutil.copy(
            self.project_root / "src" / "inference" / "requirements.txt",
            inference_code_dir / "requirements.txt"
        )

        # Repackage
        inference_tar_path = self.output_dir / "inference_model.tar.gz"
        with tarfile.open(inference_tar_path, 'w:gz') as tar:
            tar.add(model_dir, arcname=".")

        # Upload to S3
        s3_key = f"models/{training_job_name}/model.tar.gz"
        self.s3_client.upload_file(
            str(inference_tar_path),
            self.s3_bucket,
            s3_key
        )

        model_s3_uri = f"s3://{self.s3_bucket}/{s3_key}"
        console.print(f"[magenta2]→[/magenta2] Model ready at [dim]{model_s3_uri}[/dim]")

        return model_s3_uri

    def deploy_endpoint(self, model_s3_uri: str):
        """Deploy SageMaker endpoint using CDK."""
        self._print_stage(5, "Deploy Endpoint")

        cdk_dir = self.project_root / "cdk"

        # Run CDK deploy
        console.print("[dim]Deploying infrastructure...[/dim]")

        cmd = [
            "cdk", "deploy",
            "--app", "python3 app.py",
            "--require-approval", "never",
            "-c", f"model_data_url={model_s3_uri}",
            "-c", f"endpoint_name={self.config.deployment.endpoint_name}",
            "-c", f"memory_mb={self.config.deployment.memory_mb}",
            "-c", f"max_concurrency={self.config.deployment.max_concurrency}",
        ]

        result = subprocess.run(
            cmd,
            cwd=cdk_dir,
            capture_output=False,
            text=True
        )

        if result.returncode != 0:
            console.print("[red]CDK deployment failed[/red]")
            sys.exit(1)

        console.print(f"[magenta2]→[/magenta2] Endpoint deployed: [dim]{self.config.deployment.endpoint_name}[/dim]")

    def test_endpoint(self):
        """Test the deployed endpoint."""
        self._print_stage(6, "Test Endpoint")

        # Save training metrics if available
        training_metrics_file = self.output_dir / "training_metrics.json"
        if not training_metrics_file.exists() and self.training_metrics:
            training_metrics_file.write_text(json.dumps(self.training_metrics))

        # Call the test script
        test_script = self.project_root / "scripts" / "test_endpoint.py"
        endpoint_name = self.config.deployment.endpoint_name
        region = self.config.get_aws_region()

        cmd = ["python3", str(test_script), "--endpoint-name", endpoint_name, "--region", region]
        if training_metrics_file.exists():
            cmd.extend(["--training-metrics-file", str(training_metrics_file)])

        result = subprocess.run(cmd, capture_output=False, text=True)

        if result.returncode != 0:
            console.print("[yellow]Warning: Endpoint testing encountered issues[/yellow]")
            return {'success': False}

        return {'success': True}

    def _print_final_summary(self, test_results):
        """Print final pipeline summary with timing breakdown."""
        console.print()
        console.print("[bold magenta2]" + "=" * 60 + "[/bold magenta2]")
        console.print("[bold magenta2]Pipeline Complete[/bold magenta2]")
        console.print("[bold magenta2]" + "=" * 60 + "[/bold magenta2]")
        console.print()

        # Show timing breakdown
        total_time = time.time() - self.start_time
        console.print("[cyan]Timing Breakdown:[/cyan]")

        if 'data_generation' in self.stage_times:
            mins = self.stage_times['data_generation'] / 60
            console.print(f"  Data Generation: {mins:.1f} min")

        if 'training' in self.stage_times:
            mins = self.stage_times['training'] / 60
            console.print(f"  SageMaker Training: {mins:.1f} min")

        if 'deployment' in self.stage_times:
            mins = self.stage_times['deployment'] / 60
            console.print(f"  Cloud Deployment: {mins:.1f} min")

        if 'testing' in self.stage_times:
            mins = self.stage_times['testing'] / 60
            console.print(f"  Testing: {mins:.1f} min")

        console.print(f"  [bold]Total: {total_time / 60:.1f} min[/bold]")
        console.print()


def main():
    parser = argparse.ArgumentParser(
        description="Multi-task text classifier pipeline"
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config/tasks.yaml',
        help='Path to configuration file'
    )

    parser.add_argument(
        '--skip-data-generation',
        action='store_true',
        help='Skip data generation stage'
    )

    parser.add_argument(
        '--data-generation-only',
        action='store_true',
        help='Only run data generation, then exit'
    )

    parser.add_argument(
        '--regenerate-task',
        type=str,
        help='Regenerate data for a specific task only'
    )

    parser.add_argument(
        '--continue-on-validation-error',
        action='store_true',
        help='Continue pipeline even if validation fails'
    )

    parser.add_argument(
        '--force-training',
        action='store_true',
        help='Force a new training run even if a completed one exists'
    )

    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only run endpoint testing (skip all other stages)'
    )

    args = parser.parse_args()

    # Run pipeline
    pipeline = Pipeline(args.config, args)
    pipeline.run()


if __name__ == "__main__":
    main()
