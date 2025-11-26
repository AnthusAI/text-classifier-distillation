# AGENTS.md - Architecture & Design Decisions

This document captures the key architectural decisions and design rationale for the multi-task text classifier distillation system. It's intended for AI coding assistants to understand the project's structure and reasoning.

## Project Overview

A serverless multi-task text classification system that:
1. Uses LLMs to generate synthetic training data
2. Trains a single multi-head MobileBERT model for multiple binary classification tasks
3. Deploys to AWS SageMaker Serverless Inference
4. Provides a single API endpoint that returns predictions for ALL tasks simultaneously

## Core Architectural Decisions

### 1. Multi-Head Architecture (CRITICAL)

**Decision:** Use a shared MobileBERT encoder with task-specific binary classification heads (Offline Knowledge Distillation).

**Rationale:**
- **Standard approach** in multi-task learning literature (MT-DNN, BERT-MTL patterns)
- **Efficiency:** Single forward pass through encoder → all task predictions
- **Better generalization:** Shared representations benefit from all training data
- **Smaller deployment:** One model file vs N separate models

**Implementation:**
```
Input Text
    ↓
MobileBERT Encoder (shared, 512-dim hidden state)
    ↓
[CLS] token pooled output
    ↓
    ├─→ Task 1 Head: Linear(512 → 2)
    ├─→ Task 2 Head: Linear(512 → 2)
    └─→ Task N Head: Linear(512 → 2)
```

**Training:** Multi-task loss (sum of per-task cross-entropy losses)

**Trade-off:** Regenerating data for one task requires retraining ALL heads. This is acceptable because:
- Training is fast (~13-15 min on SageMaker)
- All tasks benefit from shared representations
- Alternative (N separate models) is significantly less efficient

### 2. LLM-Based Synthetic Data Generation

**Decision:** Use GPT-4o-mini (via LiteLLM) to generate training examples.

**Rationale:**
- **Cost-effective:** GPT-4o-mini is cheap for synthetic data (~$0.20/1M tokens)
- **Quality:** Modern LLMs generate realistic, diverse examples
- **Flexibility:** Easy to adjust instructions without manual labeling
- **Provider flexibility:** LiteLLM allows easy switching between providers

**Batching Strategy:**
- Generate in **batches of 20 examples** per LLM call (configurable)
- For 1000 examples: **50 API calls**
- **3000 tokens per call** (150 tokens/example × 20)
- **Incremental saves** after each batch (resilient to interruptions)

**Two-stage process:**
1. **Generation:** LLM generates examples with varied lengths (batched)
2. **Review:** Same or different LLM reviews samples, suggests corrections
3. **Hard Negatives:** Mix other tasks' positives as negatives (see below)

**File-based workflow:** Examples saved to plain text files (one example per line).

**Why batching?**
- LLMs can't generate 1000 examples in one call (token limits)
- 20 per batch is sweet spot: fast enough, quality is good
- Progress bars show real-time progress
- Can resume if interrupted

**CRITICAL: Hard Negatives Strategy (Added 2025-11-25)**

**Problem Identified:** Initial approach generated negative examples that were all "generic factoids" while positives were "specific queries". The shared encoder learned a shortcut: "specific query = positive, factoid = negative" instead of learning semantic task differences.

**Solution:** After generating all examples, run `scripts/create_hard_negatives.py` to mix in **hard negatives**:
- For each task, 50% of negative examples are **other tasks' positive examples**
- For example, `image_processing_question` negatives now include:
  - "I can't log into my new account" (from `new_account_problem`)
  - "The app crashes when I click submit" (from `technical_error_report`)
  - "URGENT: Need help now!" (from `urgent_request`)

**Why This Works:**
- Forces model to learn **semantic differences** between tasks, not just query vs factoid
- Hard negatives are realistic user queries that look like positives but belong to different tasks
- Model must discriminate based on content, not just format/style

**Implementation:**
Hard negatives are **automatically created** as part of the data generation pipeline. After splitting data into train/val/test, the pipeline automatically mixes in hard negatives before training begins.

For manual control, you can also run:
```bash
python scripts/create_hard_negatives.py --hard-ratio 0.5
```

This is essential for multi-task learning with overlapping input distributions.

### 3. Length Diversity Strategy

**Problem:** Need diverse text lengths for robust model.

**Solution:** Vary target length ranges during generation:
- Split max_length range into segments (short/medium/long)
- Randomly sample from different segments
- Prompt LLM with length guidance ("very brief", "medium", etc.)

**Validation:** Compute and display length histograms to ensure diversity.

### 4. Training Infrastructure: SageMaker Training Jobs

**Decision:** Use SageMaker Training Jobs (not local training).

**Rationale:**
- **Reproducibility:** Training environment is consistent
- **Scalability:** Can use larger instances if needed (currently using `ml.g4dn.2xlarge` or `xlarge`)
- **Logging:** CloudWatch logs are automatically available
- **Model artifacts:** Automatically saved to S3

**Trade-off:** Slightly more complex than local training, but worth it for production system.

### 5. Inference: SageMaker Serverless

**Decision:** Deploy to SageMaker Serverless Inference (not real-time endpoint).

**Rationale:**
- **Cost:** Pay only for inference time (no idle costs)
- **Auto-scaling:** 0 to max_concurrency automatically
- **Simplicity:** No infrastructure management

**Trade-off:** Cold start latency (30-60s first request). Acceptable for:
- Internal tools
- Async batch processing
- Low-frequency requests

### 6. Single Pipeline Script Design

**Decision:** One `run_pipeline.py` script with flags, not separate scripts.

**User requirement:** "I want one single script that does everything"

**Flags:**
- `--skip-data-generation`: Skip to training (for infrastructure debugging)
- `--data-generation-only`: Only generate data
- `--regenerate-task TASK_ID`: Regenerate one task, retrain all

**Rationale:**
- **Simplicity:** One command to rule them all
- **Flexibility:** Flags enable iteration during development
- **Production-ready:** Same script works for initial deployment and updates

### 7. Configuration Management

**Decision:** YAML config file (because: DevOps) + .env for secrets.

**Structure:**
```yaml
llm:          # LLM provider and models
model:        # MobileBERT training hyperparameters
data:         # Data generation config
deployment:   # SageMaker deployment config
tasks:        # List of classification tasks
```

**Each task defines:**
- `id`: Unique identifier
- `description`: Plain English task description
- `positive_instruction`: How to generate positive examples
- `negative_instruction`: How to generate negative examples
- `examples_per_class`: Optional override

**Rationale:**
- **Declarative:** Define tasks, not implementation
- **Extensible:** Easy to add new tasks
- **Version control friendly:** YAML diffs are readable

### 8. Data Organization

**Local:**
```
data/local/
  task_id/
    train/
      positive.txt
      negative.txt
    val/
      positive.txt
      negative.txt
    test/
      positive.txt
      negative.txt
```

**S3:**
```
s3://bucket/training-data/
  task_id/
    train/
      positive.txt
      negative.txt
    val/...
    test/...
```

**Format:** Plain text, one example per line (not JSONL)

**Rationale:**
- **Simplicity:** Plain text is easier to read, edit, and debug
- **LLM-friendly:** Reviewer LLM can suggest edits without JSON syntax concerns
- **Clear separation:** By task, split, and label
- **Easy to inspect:** Just open the file in any text editor

**Duplicate Avoidance:**
- Generator loads existing examples from file before generating new batches
- Samples up to 20 existing examples to include in LLM prompt
- Explicit instruction: "Do NOT duplicate these or create very similar variations"
- Prevents redundant examples across generation runs

### 9. Model Packaging for Inference

**Critical:** SageMaker inference requires specific structure:

```
model.tar.gz
├── config.json              # HuggingFace model config
├── pytorch_model.bin        # Model weights
├── task_names.json          # Custom: list of task IDs
├── tokenizer_config.json    # Tokenizer config
├── vocab.txt                # Vocabulary
└── code/
    ├── inference.py         # SageMaker handler
    ├── train_model.py       # Model architecture (copied from training)
    └── requirements.txt     # Runtime dependencies
```

**Why:** SageMaker's PyTorch container:
1. Extracts tar.gz
2. Installs `code/requirements.txt`
3. Imports `code/inference.py`
4. Calls model_fn(), input_fn(), predict_fn(), output_fn()

### 10. CloudWatch Log Streaming

**Decision:** Stream training logs to terminal in real-time.

**Implementation:**
- Poll CloudWatch Logs API every 5 seconds
- Display new log events immediately
- Check training job status
- Exit when job completes/fails

**Rationale:**
- **User requirement:** "I want to see it all happening clearly"
- **Debugging:** Immediate feedback on training progress
- **Progress tracking:** Shows epochs, loss, accuracy in real-time

## Key Design Patterns

### 1. Progressive Enhancement
- Basic: Generate data → train → deploy
- Advanced: Add data review, validation, quality checks
- All stages are modular and can be skipped/customized

### 2. Fail-Fast Validation
- Validate data before uploading to S3
- Check counts, lengths, non-empty strings
- Option to continue on validation errors (for iteration)

### 3. Incremental Saves
- Data generator saves examples incrementally
- Can resume if interrupted
- Each task generates independently

### 4. Beautiful Terminal Output
- Use `rich` library for progress bars, tables, panels
- Color-coded status (green=success, red=error, yellow=warning)
- Structured output makes debugging easy

## Technology Choices

### Core ML Stack
- **Model:** `google/mobilebert-uncased` (100MB, CPU-friendly, fast inference)
- **Framework:** PyTorch 2.3 + HuggingFace Transformers
- **Training:** AdamW optimizer, linear warmup schedule
- **Loss:** Cross-entropy (per-task), summed for multi-task

### AWS Services
- **S3:** Data and model artifact storage
- **SageMaker Training:** Managed training jobs (ml.g4dn.xlarge GPU by default)
- **SageMaker Serverless Inference:** Pay-per-use inference
- **CloudWatch Logs:** Training and inference logs
- **IAM:** Least-privilege roles

### Python Dependencies
- **litellm:** LLM provider abstraction
- **boto3:** AWS SDK
- **aws-cdk-lib:** Infrastructure as code
- **rich:** Beautiful terminal output
- **transformers:** HuggingFace models
- **torch:** Deep learning

## Common Pitfalls Avoided

### 1. Don't Use Separate Models Per Task
❌ Train N independent BERT models
✅ One shared encoder, N task heads

### 2. Don't Skip Data Review
❌ Trust LLM-generated data blindly
✅ LLM review pass catches obvious errors

### 3. Don't Validate Too Strictly
❌ Enforce punctuation, capitalization rules
✅ Just check counts, lengths, non-empty

### 4. Don't Local Train for Production
❌ "Works on my machine" training
✅ SageMaker Training Jobs for reproducibility

### 5. Don't Block on Cold Starts
❌ Provision always-on endpoint
✅ Serverless is fine for internal tools

## Extending the System

### Adding a New Task
1. Add entry to `config/tasks.yaml`
2. Run `python scripts/run_pipeline.py`
3. System regenerates data for new task, retrains all heads

### Changing Model Architecture
1. Edit `src/training/model.py`
2. Update `src/inference/inference.py` accordingly
3. Retrain and redeploy

### Using a Different LLM
1. Update `llm.generation_model` in YAML
2. Ensure LiteLLM supports the model
3. No code changes needed

### Scaling Up
1. Increase `training_instance_type` in YAML (e.g., ml.p3.2xlarge for GPU)
2. Increase `memory_mb` for inference if needed
3. System handles scaling automatically

## Performance Expectations

### Data Generation
- ~500-1000 examples/minute (depends on LLM API speed)
- Cost: ~$0.01-0.05 per 1000 examples (GPT-4o-mini)

### Training
- MobileBERT on ml.g4dn.xlarge (GPU): ~5-10 min for 3 epochs
- MobileBERT on ml.m5.xlarge (CPU): ~15-30 min for 3 epochs
- 4 tasks × 2000 examples/task = ~16K total examples
- Cost: ~$0.10-0.20 per training run (GPU)

### Inference
- Cold start: 30-60 seconds
- Warm latency: 200-500ms per request
- Cost: ~$0.000025 per request (4GB memory)

### Storage
- Model artifacts: ~150MB compressed
- Training data: ~5MB per 1000 examples
- S3 costs: < $1/month for typical usage

## Future Enhancements

### Potential Improvements
1. **Batch inference:** Process multiple texts in one request
2. **Active learning:** Identify low-confidence predictions, get human labels
3. **Model distillation:** Further compress model with knowledge distillation
4. **Multi-label:** Support tasks with multiple positive labels
5. **Monitoring:** Add CloudWatch dashboards for inference metrics

### Not Recommended
- ❌ Real-time endpoint (unless high-volume, can't tolerate cold starts)
- ❌ Separate models (loses efficiency of shared representations)
- ❌ Manual data labeling (LLM generation is faster and cheaper)

## Debug Checklist

If something breaks:

1. **Data generation fails:**
   - Check OpenAI API key in `.env`
   - Check LiteLLM model name
   - Inspect generated JSONL files

2. **Training fails:**
   - Check CloudWatch logs for error
   - Verify S3 data upload completed
   - Check training hyperparameters (batch size, learning rate)

3. **Inference fails:**
   - Check model.tar.gz structure (must have `code/` directory)
   - Verify `inference.py` can import `train_model.py`
   - Check SageMaker endpoint status

4. **CDK deployment fails:**
   - Run `cdk bootstrap` if first time
   - Check AWS credentials and region
   - Verify model S3 URL is accessible

## Key Files Reference

**Configuration:**
- `config/tasks.yaml` - Task definitions
- `.env` - API keys

**Core Logic:**
- `src/training/model.py` - Multi-head architecture
- `src/training/train.py` - Training script
- `src/inference/inference.py` - SageMaker handler
- `scripts/run_pipeline.py` - Main orchestration

**Infrastructure:**
- `cdk/stacks/sagemaker_stack.py` - Endpoint deployment
- `cdk/app.py` - CDK entry point

**Data Generation:**
- `src/data_generation/generator.py` - LLM generation
- `src/data_generation/reviewer.py` - LLM review
- `src/data_generation/validator.py` - Validation & stats

## Current Status

### System Status: ✅ Fully Operational

The complete end-to-end pipeline is working and ready for use:

1. **Data Generation** - LLM-generated synthetic training data with hard negatives
2. **Training** - GPU-accelerated SageMaker training (~13 minutes)
3. **Deployment** - Serverless SageMaker inference endpoint
4. **Evaluation** - Automated testing with balanced test cases

### Current Test Results

Latest training run achieved **86.8% overall test accuracy** with varied per-task performance:
- `image_processing_question`: 99.0%
- `new_account_problem`: 79.5%
- `technical_error_report`: 84.4%
- `urgent_request`: 84.2%

The model correctly discriminates between tasks based on semantic content.

### Running the Pipeline

From a fresh clone (no generated data):

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-key-here"

# Run complete pipeline: data generation → training → deployment → testing
python scripts/run_pipeline.py 2>&1 | tee pipeline.log

# Force new training (skip idempotency check):
python scripts/run_pipeline.py --force-training 2>&1 | tee pipeline.log
```

**First run** (no cached data or models):
- Data generation: ~7-8 minutes (parallel async generation)
- Training: ~13 minutes
- Deployment: ~5 minutes
- Testing: ~2 minutes
- **Total: ~25-30 minutes**

**Subsequent runs** (with cached data/models):
- Data generation: skipped (idempotent)
- Training: skipped (uses `output/.training_job`)
- Deployment: ~5 minutes (updates endpoint)
- Testing: ~2 minutes
- **Total: ~7-10 minutes**

### Key Implementation Details

**Pipeline Idempotency:**
- **Data generation**: Checks existing files, generates only missing examples (can resume if interrupted)
- **Training**: Saves job name to `output/.training_job`, reuses if completed
- **Splits**: Checks if train/val/test already exist before splitting
- **Hard negatives**: Recreates on each run to ensure 50/50 mix
- All stages can be resumed after interruption

**Parallel Data Generation:**
- Generates all 8 files (4 tasks × 2 labels) simultaneously using asyncio
- Uses litellm's async API for I/O-bound LLM calls
- Significantly faster than sequential generation (~7min vs ~30min)

**Training Monitoring:**
- Robust status polling (checks job status first, logs second)
- Handles AWS API timeouts and errors gracefully
- 5-hour timeout safety valve prevents infinite loops
- Fixed log streaming won't block pipeline progress

**Hard Negatives (Critical for Multi-Task Learning):**
- 50% of each task's negative examples are OTHER tasks' positive examples
- Forces model to learn semantic differences, not just "query vs factoid"
- Automatically applied during data generation pipeline

**Preprocessing Consistency:**
- Training and inference MUST use identical tokenization
- Both use `padding='max_length'` with `max_length=128`
- MobileBERT is sensitive to sequence length differences

**CDK Deployment:**
- Model and endpoint config names include hash suffix for uniqueness
- Allows CloudFormation to replace resources during updates
- Endpoint name stays fixed for consistent API access

---

**Last Updated:** 2025-11-25

**For Questions:** Review this doc first, then check README.md for user-facing info.
