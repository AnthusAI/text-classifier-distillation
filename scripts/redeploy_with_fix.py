#!/usr/bin/env python3
"""
Redeploy the model with fixed inference.py (padding fix).

This script:
1. Downloads the trained model from the latest training job
2. Repackages it with the FIXED inference.py
3. Uploads to S3
4. Redeploys the endpoint with CDK
"""
import sys
import boto3
import tarfile
import shutil
from pathlib import Path
import subprocess

# Configuration
TRAINING_JOB_NAME = "multi-task-classifier-2025-11-25-18-57-54"
REGION = "us-west-2"
ENDPOINT_NAME = "multi-task-classifier"

# Setup
project_root = Path(__file__).parent.parent
output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)

s3 = boto3.client('s3', region_name=REGION)
sagemaker = boto3.client('sagemaker', region_name=REGION)

print(f"Repackaging model from training job: {TRAINING_JOB_NAME}")
print(f"Region: {REGION}")

# Step 1: Get S3 bucket and model artifacts URI
response = sagemaker.describe_training_job(TrainingJobName=TRAINING_JOB_NAME)
model_artifacts_uri = response['ModelArtifacts']['S3ModelArtifacts']
print(f"✓ Model artifacts: {model_artifacts_uri}")

# Parse S3 URI
import urllib.parse
parsed = urllib.parse.urlparse(model_artifacts_uri)
bucket = parsed.netloc
key = parsed.path.lstrip('/')

# Step 2: Download trained model
model_tar_path = output_dir / "model.tar.gz"
print(f"Downloading model...")
s3.download_file(bucket, key, str(model_tar_path))
print(f"✓ Downloaded to {model_tar_path}")

# Step 3: Extract model
model_dir = output_dir / "model"
if model_dir.exists():
    shutil.rmtree(model_dir)
model_dir.mkdir()

print("Extracting model...")
with tarfile.open(model_tar_path, 'r:gz') as tar:
    tar.extractall(model_dir)
print(f"✓ Extracted to {model_dir}")

# Step 4: Add inference code with FIX
inference_code_dir = model_dir / "code"
inference_code_dir.mkdir(exist_ok=True)

print("Adding FIXED inference code...")

# Copy FIXED inference.py
shutil.copy(
    project_root / "src" / "inference" / "inference.py",
    inference_code_dir / "inference.py"
)

# Copy model.py as train_model.py
shutil.copy(
    project_root / "src" / "training" / "model.py",
    inference_code_dir / "train_model.py"
)

# Copy requirements.txt
shutil.copy(
    project_root / "src" / "inference" / "requirements.txt",
    inference_code_dir / "requirements.txt"
)

print("✓ Added code/ directory with FIXED inference.py")

# Step 5: Repackage
inference_tar_path = output_dir / "inference_model_fixed.tar.gz"
print("Repackaging model...")
with tarfile.open(inference_tar_path, 'w:gz') as tar:
    tar.add(model_dir, arcname=".")
print(f"✓ Repackaged to {inference_tar_path}")

# Step 6: Upload to S3
s3_key = f"models/{TRAINING_JOB_NAME}/model_fixed.tar.gz"
print(f"Uploading to s3://{bucket}/{s3_key}...")
s3.upload_file(str(inference_tar_path), bucket, s3_key)
model_s3_uri = f"s3://{bucket}/{s3_key}"
print(f"✓ Uploaded to {model_s3_uri}")

# Step 7: Deploy with CDK
print(f"\nDeploying endpoint: {ENDPOINT_NAME}")
cdk_dir = project_root / "cdk"

cmd = [
    "cdk", "deploy",
    "--app", "python3 app.py",
    "--require-approval", "never",
    "-c", f"model_data_url={model_s3_uri}",
    "-c", f"endpoint_name={ENDPOINT_NAME}",
    "-c", "memory_mb=4096",
    "-c", "max_concurrency=1",
]

result = subprocess.run(cmd, cwd=cdk_dir)

if result.returncode != 0:
    print("\n❌ CDK deployment failed")
    sys.exit(1)

print(f"\n✅ Endpoint deployed successfully: {ENDPOINT_NAME}")
print(f"   Region: {REGION}")
print(f"   Model: {model_s3_uri}")
print("\nTest with:")
print(f"  python scripts/test_endpoint.py --endpoint-name {ENDPOINT_NAME} --region {REGION}")
