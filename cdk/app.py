#!/usr/bin/env python3
"""
CDK app for deploying multi-task text classifier.
"""
import os
import aws_cdk as cdk
from stacks import TextClassifierDistillationStack


app = cdk.App()

# Get configuration from context
model_data_url = app.node.try_get_context("model_data_url")
endpoint_name = app.node.try_get_context("endpoint_name") or "multi-task-classifier"
memory_mb = int(app.node.try_get_context("memory_mb") or 4096)
max_concurrency = int(app.node.try_get_context("max_concurrency") or 10)

if not model_data_url:
    raise ValueError(
        "model_data_url is required. "
        "Pass it with: cdk deploy -c model_data_url=s3://bucket/model.tar.gz"
    )

# Create stack
TextClassifierDistillationStack(
    app,
    "TextClassifierDistillationStack",
    model_data_url=model_data_url,
    endpoint_name=endpoint_name,
    memory_mb=memory_mb,
    max_concurrency=max_concurrency,
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1")
    )
)

app.synth()
