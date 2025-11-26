"""
CDK Stack for deploying multi-task text classifier to SageMaker Serverless Inference.
"""
from aws_cdk import (
    Stack,
    CfnOutput,
    Duration,
    aws_s3 as s3,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
    aws_lambda as _lambda,
    aws_apigateway as apigateway,
)
from constructs import Construct


class TextClassifierDistillationStack(Stack):
    """CDK Stack for SageMaker Serverless Inference endpoint."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        model_data_url: str,
        endpoint_name: str,
        memory_mb: int = 4096,
        max_concurrency: int = 10,
        **kwargs
    ) -> None:
        """
        Initialize the SageMaker stack.

        Args:
            scope: CDK scope
            construct_id: Stack ID
            model_data_url: S3 URL to model.tar.gz (e.g., s3://bucket/model.tar.gz)
            endpoint_name: Name for the SageMaker endpoint
            memory_mb: Memory allocation in MB (default: 4096)
            max_concurrency: Max concurrent requests (default: 10)
            **kwargs: Additional stack arguments
        """
        super().__init__(scope, construct_id, **kwargs)

        # Extract bucket name and unique identifier from model URL
        # model_data_url format: s3://bucket-name/models/training-job-name/model.tar.gz
        bucket_name = model_data_url.split("/")[2]

        # Extract training job name or timestamp for unique resource names
        import hashlib
        model_hash = hashlib.md5(model_data_url.encode()).hexdigest()[:8]
        unique_suffix = model_hash

        # IAM role for SageMaker with inline policy (avoids timing issues)
        sagemaker_role = iam.Role(
            self,
            "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "AmazonSageMakerFullAccess"
                )
            ],
            inline_policies={
                "S3ModelAccess": iam.PolicyDocument(
                    statements=[
                        iam.PolicyStatement(
                            actions=[
                                "s3:GetObject",
                                "s3:ListBucket",
                            ],
                            resources=[
                                f"arn:aws:s3:::{bucket_name}",
                                f"arn:aws:s3:::{bucket_name}/*",
                            ],
                        )
                    ]
                )
            },
        )

        # SageMaker Model
        # Using PyTorch 2.3 inference container
        pytorch_inference_image = (
            f"763104351884.dkr.ecr.{self.region}.amazonaws.com/"
            f"pytorch-inference:2.3.0-cpu-py311"
        )

        model = sagemaker.CfnModel(
            self,
            "MultiTaskModel",
            execution_role_arn=sagemaker_role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=pytorch_inference_image,
                model_data_url=model_data_url,
                environment={
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": model_data_url,
                    "SAGEMAKER_REGION": self.region,
                },
            ),
            model_name=f"{endpoint_name}-model-{unique_suffix}",
        )

        # Serverless Endpoint Configuration
        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "EndpointConfig",
            endpoint_config_name=f"{endpoint_name}-config-{unique_suffix}",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    model_name=model.model_name,
                    variant_name="AllTraffic",
                    serverless_config=sagemaker.CfnEndpointConfig.ServerlessConfigProperty(
                        max_concurrency=max_concurrency,
                        memory_size_in_mb=memory_mb,
                    ),
                )
            ],
        )
        endpoint_config.add_dependency(model)

        # SageMaker Endpoint
        endpoint = sagemaker.CfnEndpoint(
            self,
            "Endpoint",
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_config.endpoint_config_name,
        )
        endpoint.add_dependency(endpoint_config)

        # Lambda function to invoke SageMaker endpoint
        # This provides a simple HTTP interface via API Gateway
        lambda_role = iam.Role(
            self,
            "LambdaExecutionRole",
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name(
                    "service-role/AWSLambdaBasicExecutionRole"
                )
            ],
            inline_policies={
                "InvokeSageMaker": iam.PolicyDocument(
                    statements=[
                        iam.PolicyStatement(
                            actions=["sagemaker:InvokeEndpoint"],
                            resources=[
                                f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/{endpoint_name}"
                            ],
                        )
                    ]
                )
            },
        )

        # Lambda function code
        lambda_code = f'''
import json
import boto3

sagemaker_runtime = boto3.client('sagemaker-runtime', region_name='{self.region}')
ENDPOINT_NAME = '{endpoint_name}'

def handler(event, context):
    try:
        # Parse request body
        body = json.loads(event.get('body', '{{}}'))
        text = body.get('text', '')

        if not text:
            return {{
                'statusCode': 400,
                'headers': {{
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*',
                    'Access-Control-Allow-Headers': 'Content-Type',
                    'Access-Control-Allow-Methods': 'POST, OPTIONS'
                }},
                'body': json.dumps({{'error': 'Missing required field: text'}})
            }}

        # Invoke SageMaker endpoint
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType='application/json',
            Body=json.dumps({{'text': text}})
        )

        # Parse response
        result = json.loads(response['Body'].read())

        return {{
            'statusCode': 200,
            'headers': {{
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Headers': 'Content-Type',
                'Access-Control-Allow-Methods': 'POST, OPTIONS'
            }},
            'body': json.dumps(result)
        }}

    except Exception as e:
        return {{
            'statusCode': 500,
            'headers': {{
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Headers': 'Content-Type',
                'Access-Control-Allow-Methods': 'POST, OPTIONS'
            }},
            'body': json.dumps({{'error': str(e)}})
        }}
'''

        # Create Lambda function
        lambda_fn = _lambda.Function(
            self,
            "ClassifierFunction",
            runtime=_lambda.Runtime.PYTHON_3_11,
            handler="index.handler",
            code=_lambda.Code.from_inline(lambda_code),
            role=lambda_role,
            timeout=Duration.seconds(30),
            memory_size=256,  # 256MB is enough for the Lambda proxy
            environment={
                "ENDPOINT_NAME": endpoint_name
                # AWS_REGION is automatically provided by Lambda runtime
            }
        )

        # Create API Gateway REST API
        api = apigateway.RestApi(
            self,
            "ClassifierAPI",
            rest_api_name=f"{endpoint_name}-api",
            description="Public HTTP API for text classification",
            default_cors_preflight_options=apigateway.CorsOptions(
                allow_origins=apigateway.Cors.ALL_ORIGINS,
                allow_methods=apigateway.Cors.ALL_METHODS,
                allow_headers=["Content-Type", "Authorization"]
            )
        )

        # Add /classify endpoint
        classify_resource = api.root.add_resource("classify")
        classify_integration = apigateway.LambdaIntegration(
            lambda_fn,
            proxy=True,
            integration_responses=[
                apigateway.IntegrationResponse(
                    status_code="200",
                    response_parameters={
                        "method.response.header.Access-Control-Allow-Origin": "'*'"
                    }
                )
            ]
        )

        classify_resource.add_method(
            "POST",
            classify_integration,
            method_responses=[
                apigateway.MethodResponse(
                    status_code="200",
                    response_parameters={
                        "method.response.header.Access-Control-Allow-Origin": True
                    }
                )
            ]
        )

        # Outputs
        CfnOutput(
            self,
            "EndpointName",
            value=endpoint.endpoint_name,
            description="SageMaker Serverless Endpoint Name"
        )

        CfnOutput(
            self,
            "ModelDataURL",
            value=model_data_url,
            description="S3 URL to model artifacts"
        )

        CfnOutput(
            self,
            "SageMakerRoleArn",
            value=sagemaker_role.role_arn,
            description="SageMaker Execution Role ARN"
        )

        CfnOutput(
            self,
            "ApiUrl",
            value=f"{api.url}classify",
            description="Public HTTP API URL (POST with JSON body: {{\"text\": \"your text\"}})"
        )

        CfnOutput(
            self,
            "ApiId",
            value=api.rest_api_id,
            description="API Gateway REST API ID"
        )
