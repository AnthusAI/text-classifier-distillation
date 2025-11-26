# Getting Started

This guide will get you from zero to a deployed multi-task text classifier in **~45 minutes**.

## Prerequisites

### Required
- **Python 3.9+** installed
- **AWS account** with CLI configured
- **Node.js 14+** for AWS CDK
- **OpenAI API key**

### AWS Permissions Needed
Your AWS user/role needs:
- S3 (create buckets, upload/download objects)
- SageMaker (training jobs, endpoints)
- IAM (create roles)
- CloudWatch Logs (read logs)
- CloudFormation (CDK deployment)

## Step-by-Step Setup

### 1. Clone and Install Dependencies

```bash
# Clone the repository
cd text-classifier-distillation

# Install Python dependencies
pip install -r requirements.txt

# Install CDK dependencies
cd cdk
pip install -r requirements.txt
cd ..

# Install AWS CDK (if not already installed)
npm install -g aws-cdk

# Bootstrap CDK (first time only)
cdk bootstrap
```

### 2. Configure AWS CLI

```bash
# Configure AWS credentials
aws configure

# Test AWS access
aws s3 ls  # Should list your S3 buckets
aws sagemaker list-training-jobs --max-results 1  # Should work without error
```

### 3. Set Up Environment Variables

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your OpenAI API key
# Use your favorite editor (vim, nano, code, etc.)
nano .env
```

Add this line:
```
OPENAI_API_KEY=sk-your-actual-key-here
```

### 4. Review Configuration

Open `config/tasks.yaml` and review the default tasks. The example config includes:
- Image processing questions
- New account problems
- Technical error reports
- Urgent requests

You can use these as-is for your first run, or customize them.

### 5. Run the Pipeline

```bash
# Run the complete pipeline
python scripts/run_pipeline.py
```

This will:

**Stage 1: Data Generation (~7-10 min)**
- Generate 1000 positive + 1000 negative examples per task
- Uses async parallel generation for high speed
- LLM review pass for quality
- Validation and statistics
- Upload to S3

**Stage 2: Training (~13-15 min)**
- Create SageMaker Training Job (GPU-accelerated)
- Stream training logs to terminal
- Save trained model to S3

**Stage 3: Deployment (~5-10 min)**
- Package model with inference code
- Deploy via CDK to serverless endpoint
- Wait for endpoint to be in service

**Stage 4: Testing (~1 min)**
- Run test examples
- Display predictions for all tasks

### 6. Test the Endpoint

```bash
# Run dedicated test script
python scripts/test_endpoint.py

# Or use boto3 directly
python
>>> import boto3, json
>>> client = boto3.client('sagemaker-runtime', region_name='us-east-1')
>>> response = client.invoke_endpoint(
...     EndpointName='multi-task-classifier',
...     ContentType='application/json',
...     Body=json.dumps({'text': 'How do I blur an image?'})
... )
>>> print(json.loads(response['Body'].read()))
```

## What to Expect

### Data Generation Output

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Stage 1: Data Generation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Task: image_processing_question

Generating positive examples: 100%|████████| 1000/1000 [8:23<00:00, 2.0it/s]
Generating negative examples: 100%|████████| 1000/1000 [8:15<00:00, 2.0it/s]

✅ Generated 2000 examples

🔍 Reviewing examples...
✓ Applied 12 corrections to positive examples
✓ Applied 8 corrections to negative examples

✓ Validating data...
  ✓ Positive examples: 1000/1000
  ✓ Negative examples: 1000/1000

📏 Length Distribution (Positive):
    Mean: 67.3 chars
    Range: 22-127 chars

    Distribution:
      0-30  : ████████                282 (28.2%)
      31-60 : ████████████            412 (41.2%)
      61-90 : ██████                  231 (23.1%)
      91-120: ██                       65 ( 6.5%)
      120+  : █                        10 ( 1.0%)

✅ PASSED
```

### Training Output

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Stage 4: SageMaker Training
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Starting training job: multi-task-classifier-2024-11-25-14-23-45

📊 Streaming training logs...

Status: InProgress

2024-11-25 14:25:12 [INFO] Loading tokenizer...
2024-11-25 14:25:15 [INFO] Loading data...
2024-11-25 14:25:18 [INFO] Loaded 6400 training examples across 4 tasks
2024-11-25 14:25:20 [INFO] Initializing model...
2024-11-25 14:25:25 [INFO] Model: MobileBERT with 4 task heads

Epoch 1/3: 100%|████████████| 400/400 [8:34<00:00, 1.29s/it]
  Train Loss: 0.3421 | Val Acc: 0.8523

  Per-task Val Accuracy:
    image_processing_question: 0.8612
    new_account_problem: 0.8723
    technical_error_report: 0.8234
    urgent_request: 0.8523

  ✓ New best model (accuracy: 0.8523)

[... epochs 2 and 3 ...]

✓ Training complete!
```

### Test Output

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Stage 7: Test Endpoint
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Test: How do I resize an image in Python?

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Task                      ┃ Prediction ┃ Confidence ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ image_processing_question │ positive   │ 96.7%      │
│ new_account_problem       │ negative   │ 99.2%      │
│ technical_error_report    │ negative   │ 97.8%      │
│ urgent_request            │ negative   │ 99.5%      │
└───────────────────────────┴────────────┴────────────┘
```

## Common First-Time Issues

### Issue: "OpenAI API key not found"

**Solution:**
```bash
# Check .env file exists
ls -la .env

# Check it contains the key
cat .env | grep OPENAI_API_KEY

# If missing, add it:
echo "OPENAI_API_KEY=sk-your-key-here" >> .env
```

### Issue: "AWS credentials not configured"

**Solution:**
```bash
# Run AWS configure
aws configure

# Enter your:
# - AWS Access Key ID
# - AWS Secret Access Key
# - Default region (e.g., us-east-1)
# - Default output format (json)
```

### Issue: "CDK bootstrap required"

**Solution:**
```bash
cd cdk
cdk bootstrap
cd ..
```

### Issue: "Permission denied" when running scripts

**Solution:**
```bash
chmod +x scripts/*.py
```

### Issue: "ModuleNotFoundError"

**Solution:**
```bash
# Make sure you're in the project root
pwd  # Should end with text-classifier-distillation

# Reinstall dependencies
pip install -r requirements.txt

# If using a virtual environment, activate it first:
source venv/bin/activate  # or
conda activate myenv
```

## Advanced: Customize Your Tasks

### 1. Edit config/tasks.yaml

```yaml
tasks:
  - id: my_custom_task
    description: "Is the input text about [YOUR TOPIC]?"
    positive_instruction: |
      Generate text examples that match [YOUR CRITERIA].
      Include [SPECIFIC DETAILS].
    negative_instruction: |
      Generate text examples that do NOT match [YOUR CRITERIA].
      Include [OTHER TOPICS].
    examples_per_class: 500  # Optional: override default
```

### 2. Run with your custom tasks

```bash
python scripts/run_pipeline.py
```

The system will automatically:
- Generate data for your new tasks
- Train the model with the right number of heads
- Deploy and test

## Next Steps

Once your endpoint is deployed:

### 1. Integrate with Your Application

```python
import boto3
import json

client = boto3.client('sagemaker-runtime', region_name='us-east-1')

def classify_text(text: str) -> dict:
    response = client.invoke_endpoint(
        EndpointName='multi-task-classifier',
        ContentType='application/json',
        Body=json.dumps({'text': text})
    )
    return json.loads(response['Body'].read())

# Use it
result = classify_text("How do I apply a filter to an image?")
print(result['classifications'])
```

### 2. Monitor in AWS Console

- **SageMaker → Endpoints:** View endpoint status, metrics
- **CloudWatch → Logs:** See inference logs
- **S3:** Browse training data and model artifacts

### 3. Cost Monitoring

- **CloudWatch → Billing:** Track SageMaker costs
- **S3 Storage:** ~$0.02/month
- **Inference:** Only pay when you make requests!

### 4. Iterate and Improve

```bash
# Regenerate data for one task
python scripts/run_pipeline.py --regenerate-task my_custom_task

# Skip data generation (reuse existing)
python scripts/run_pipeline.py --skip-data-generation

# Generate data only (test prompts)
python scripts/run_pipeline.py --data-generation-only
```

## Cleanup

When you're done experimenting:

```bash
# Destroy the endpoint
cd cdk
cdk destroy
cd ..

# Delete S3 bucket manually (has versioning/data)
aws s3 rb s3://YOUR-BUCKET-NAME --force

# Delete CloudWatch logs
aws logs delete-log-group --log-group-name /aws/sagemaker/Endpoints/multi-task-classifier
```

This removes all AWS resources and stops billing.

## Getting Help

- **Architecture docs:** See `AGENTS.md`
- **User guide:** See `README.md`
- **Issues:** Check CloudWatch logs first
- **Costs:** Review AWS Cost Explorer

## Estimated Timeline

- **Setup:** 5-10 minutes
- **Data generation:** 7-10 minutes (Parallel Async)
- **Training:** 13-15 minutes (GPU)
- **Deployment:** 5 minutes
- **Testing:** 2 minutes

**Total first run:** ~30-45 minutes

**Subsequent runs (with --skip-data-generation):** ~20-25 minutes

---

**Ready? Let's go!**

```bash
python scripts/run_pipeline.py
```

☕ Grab a coffee and watch the magic happen!
