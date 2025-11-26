#!/usr/bin/env python3
"""
Test the deployed SageMaker endpoint with balanced evaluation.

This script runs a mini-evaluation with 5 positive and 5 negative examples
per task, calculating per-task accuracy.

Usage:
    python scripts/test_endpoint.py --endpoint-name multi-task-classifier
    python scripts/test_endpoint.py --endpoint-name multi-task-classifier --text "Custom test text"
"""
import argparse
import json
import sys
import boto3
import requests
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


def get_balanced_test_cases():
    """
    Get 10 test cases per task: 5 positive, 5 negative.

    Returns:
        Dict[task_id, List[Tuple[text, expected_label]]]
    """
    return {
        'image_processing_question': [
            # 5 Positives
            ("How do I resize an image in Python?", 1),
            ("What's the best way to crop photos?", 1),
            ("How can I convert PNG to JPEG?", 1),
            ("Need help with image rotation", 1),
            ("How do I apply filters to images?", 1),
            # 5 Negatives
            ("I can't log into my account", 0),
            ("The app keeps crashing", 0),
            ("URGENT: Need help immediately!", 0),
            ("What's the difference between SQL and NoSQL?", 0),
            ("How much does the premium plan cost?", 0),
        ],
        'new_account_problem': [
            # 5 Positives
            ("I just signed up but can't log in", 1),
            ("My new account won't activate", 1),
            ("Never received verification email after signup", 1),
            ("Created account yesterday, now it says it doesn't exist", 1),
            ("Just registered but password isn't working", 1),
            # 5 Negatives
            ("How do I resize images?", 0),
            ("The server returns 500 errors", 0),
            ("This is extremely urgent!", 0),
            ("What are the pricing tiers?", 0),
            ("How can I export my data?", 0),
        ],
        'technical_error_report': [
            # 5 Positives
            ("Getting a 500 Internal Server Error", 1),
            ("Application crashes when I click submit", 1),
            ("Database connection timeout error", 1),
            ("The page won't load, just shows error 404", 1),
            ("System throws NullPointerException on startup", 1),
            # 5 Negatives
            ("How do I crop images?", 0),
            ("I can't activate my new account", 0),
            ("URGENT: Need this fixed today!", 0),
            ("What features are included?", 0),
            ("How do I cancel my subscription?", 0),
        ],
        'urgent_request': [
            # 5 Positives
            ("URGENT: Production is down, need help NOW!", 1),
            ("This is extremely time-sensitive, please respond ASAP", 1),
            ("Critical issue, client meeting in 1 hour!", 1),
            ("Emergency: system offline, users can't access", 1),
            ("Need immediate assistance, this can't wait!", 1),
            # 5 Negatives
            ("How do I resize photos?", 0),
            ("I just signed up but can't log in", 0),
            ("Getting 404 errors on the homepage", 0),
            ("What's the best way to implement caching?", 0),
            ("Can you explain how JWT authentication works?", 0),
        ],
    }


def warmup_endpoint(endpoint_name: str = None, region: str = None, api_url: str = None, num_warmup: int = 5):
    """Warm up the serverless endpoint with initial requests."""
    console.print(f"\n[dim]Warming up endpoint ({num_warmup} requests)...[/dim]")

    warmup_text = "How do I resize an image?"

    if api_url:
        # HTTP API mode
        for i in range(num_warmup):
            try:
                requests.post(
                    api_url,
                    json={'text': warmup_text},
                    headers={'Content-Type': 'application/json'},
                    timeout=30
                )
            except Exception:
                pass  # Ignore warmup errors
    else:
        # SageMaker mode
        runtime = boto3.client('sagemaker-runtime', region_name=region)
        for i in range(num_warmup):
            try:
                runtime.invoke_endpoint(
                    EndpointName=endpoint_name,
                    ContentType='application/json',
                    Body=json.dumps({'text': warmup_text})
                )
            except Exception:
                pass  # Ignore warmup errors

    console.print(f"[green]✓[/green] [dim]Endpoint warmed up[/dim]\n")


def test_endpoint_evaluation(endpoint_name: str = None, region: str = None, api_url: str = None, training_metrics: dict = None):
    """Run mini-evaluation on endpoint with balanced test cases."""

    if not api_url:
        runtime = boto3.client('sagemaker-runtime', region_name=region)
        cfn_client = boto3.client('cloudformation', region_name=region)
    else:
        runtime = None
        cfn_client = boto3.client('cloudformation', region_name=region) if region else None

    console.print(f"\n[bold magenta2]Multi-Task Classifier Evaluation[/bold magenta2]")
    if api_url:
        console.print(f"[dim]API URL:[/dim] {api_url}")
    else:
        console.print(f"[dim]Endpoint:[/dim] {endpoint_name}")
        console.print(f"[dim]Region:[/dim] {region}")
    console.print()

    # Warm up endpoint first
    warmup_endpoint(endpoint_name=endpoint_name, region=region, api_url=api_url)

    test_cases = get_balanced_test_cases()

    # Results: task_id -> {correct, total, predictions}
    results = {}
    response_times = []

    for task_id, cases in test_cases.items():
        console.print(f"\n[cyan]Testing:[/cyan] [bold]{task_id}[/bold]")
        console.print(f"[dim]{'─' * 60}[/dim]")

        correct = 0
        total = len(cases)
        predictions_detail = []

        for text, expected_label in cases:
            try:
                import time
                start_time = time.time()

                if api_url:
                    # HTTP API mode
                    response = requests.post(
                        api_url,
                        json={'text': text},
                        headers={'Content-Type': 'application/json'},
                        timeout=30
                    )
                    result = response.json()
                else:
                    # SageMaker mode
                    response = runtime.invoke_endpoint(
                        EndpointName=endpoint_name,
                        ContentType='application/json',
                        Body=json.dumps({'text': text})
                    )
                    result = json.loads(response['Body'].read())

                elapsed_ms = (time.time() - start_time) * 1000
                response_times.append(elapsed_ms)

                classification = result['classifications'][task_id]

                predicted_label = 1 if classification['prediction'] == 'positive' else 0
                is_correct = (predicted_label == expected_label)

                if is_correct:
                    correct += 1

                # Store for detailed output
                predictions_detail.append({
                    'text': text,
                    'expected': 'POS' if expected_label == 1 else 'NEG',
                    'predicted': 'POS' if predicted_label == 1 else 'NEG',
                    'correct': is_correct,
                    'confidence': classification['confidence']
                })

                # Print result
                status = "✓" if is_correct else "✗"
                exp_str = "[green]POS[/green]" if expected_label == 1 else "[yellow]NEG[/yellow]"
                pred_str = "[green]POS[/green]" if predicted_label == 1 else "[yellow]NEG[/yellow]"

                console.print(f"  {status} Expected: {exp_str}  Predicted: {pred_str}  [dim]{text[:50]}[/dim]")

            except Exception as e:
                console.print(f"[red]  ✗ Error: {e}[/red]")
                total -= 1  # Don't count failed requests

        results[task_id] = {
            'correct': correct,
            'total': total,
            'predictions': predictions_detail
        }

        # Print task summary - just correct/total, no percentages
        result_color = "green" if correct >= total * 0.8 else "yellow" if correct >= total * 0.6 else "red"
        console.print(f"\n  [{result_color}]Result: {correct}/{total}[/{result_color}]")

    # Calculate totals for summary
    total_correct = 0
    total_tests = 0

    for task_id, res in results.items():
        total_correct += res['correct']
        total_tests += res['total']

    # Calculate average response time
    avg_response_time = sum(response_times) / len(response_times) if response_times else 0

    # Final summary panel
    console.print(f"\n[bold magenta2]Pipeline Summary[/bold magenta2]")
    console.print(f"[dim]{'─' * 60}[/dim]\n")

    # Show training metrics if provided
    if training_metrics:
        console.print(f"[cyan]Training Evaluation Results:[/cyan]")
        for task_id, metrics in training_metrics.items():
            console.print(f"  {task_id}: {metrics['accuracy']:.1f}%")
        console.print()

    console.print(f"[cyan]Endpoint:[/cyan] {endpoint_name}")
    console.print(f"[cyan]Region:[/cyan] {region}")
    console.print(f"[cyan]Tests performed:[/cyan] {total_tests}")
    console.print(f"[cyan]Average response time:[/cyan] {avg_response_time:.0f}ms")
    console.print()

    # Try to get API Gateway URL from CloudFormation stack
    api_url = None
    try:
        # Look for the TextClassifierDistillationStack
        stacks = cfn_client.describe_stacks(StackName="TextClassifierDistillationStack")
        if stacks['Stacks']:
            outputs = stacks['Stacks'][0].get('Outputs', [])
            for output in outputs:
                if output['OutputKey'] == 'ApiUrl':
                    api_url = output['OutputValue']
                    break
    except Exception:
        pass  # Stack might not exist or API not deployed yet

    # Show example usage
    console.print("[cyan]Example usage:[/cyan]")

    if api_url:
        # Show HTTP API example (simpler, public)
        example_body = json.dumps({"text": "How do I resize an image?"})
        console.print(f"\n[bold]HTTP API (Public):[/bold]", style="cyan")
        console.print(f"curl -X POST {api_url} \\", style="dim")
        console.print(f"  -H 'Content-Type: application/json' \\", style="dim")
        console.print(f"  -d '{example_body}'", style="dim")
        console.print()

    # Also show SageMaker direct access
    example_body = json.dumps({"text": "How do I resize an image?"})
    console.print(f"[bold]SageMaker Endpoint (AWS CLI):[/bold]", style="cyan")
    console.print("aws sagemaker-runtime invoke-endpoint \\", style="dim")
    console.print(f"  --endpoint-name {endpoint_name} \\", style="dim")
    console.print(f"  --region {region} \\", style="dim")
    console.print(f"  --body '{example_body}' \\", style="dim")
    console.print("  --content-type 'application/json' \\", style="dim")
    console.print("  output.json && cat output.json", style="dim")
    console.print()

    return {
        'success': total_correct >= total_tests * 0.6,
        'avg_response_time_ms': avg_response_time,
        'total_tests': total_tests
    }


def test_single_text(endpoint_name: str, region: str, text: str):
    """Test endpoint with a single custom text."""

    runtime = boto3.client('sagemaker-runtime', region_name=region)

    console.print(f"\n[magenta2]Testing:[/magenta2] [white]{text}[/white]\n")

    try:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps({'text': text})
        )

        result = json.loads(response['Body'].read())

        # Display results in a table
        table = Table(show_header=True, header_style="bold magenta2", border_style="dim")
        table.add_column("Task", style="dim")
        table.add_column("Prediction", justify="center")
        table.add_column("Confidence", justify="right", style="dim")

        for task_id, classification in result['classifications'].items():
            pred = classification['prediction']
            conf = classification['confidence']

            conf_str = f"{conf:.1%}"
            pred_str = f"[green]{pred}[/green]" if pred == "positive" else f"[yellow]{pred}[/yellow]"

            table.add_row(task_id, pred_str, conf_str)

        console.print(table)
        console.print()
        return True

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]\n")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Test SageMaker endpoint with balanced evaluation"
    )

    parser.add_argument(
        '--endpoint-name',
        type=str,
        default='multi-task-classifier',
        help='Name of the SageMaker endpoint'
    )

    parser.add_argument(
        '--region',
        type=str,
        default='us-west-2',
        help='AWS region (default: us-west-2)'
    )

    parser.add_argument(
        '--text',
        type=str,
        help='Custom text to test (skips evaluation, tests single input)'
    )

    parser.add_argument(
        '--training-metrics-file',
        type=str,
        help='Path to JSON file with training metrics'
    )

    parser.add_argument(
        '--api-url',
        type=str,
        help='HTTP API URL (e.g., https://xxx.execute-api.us-west-2.amazonaws.com/prod/classify). If provided, uses HTTP instead of SageMaker.'
    )

    args = parser.parse_args()

    # Load training metrics if provided
    training_metrics = None
    if args.training_metrics_file:
        try:
            with open(args.training_metrics_file, 'r') as f:
                training_metrics = json.load(f)
        except Exception:
            pass  # Ignore if file doesn't exist

    if args.text:
        # Single text mode
        success = test_single_text(args.endpoint_name, args.region, args.text)
        sys.exit(0 if success else 1)
    else:
        # Full evaluation mode
        if args.api_url:
            # User specified API URL - test that only
            result = test_endpoint_evaluation(
                endpoint_name=args.endpoint_name,
                region=args.region,
                api_url=args.api_url,
                training_metrics=training_metrics
            )
            sys.exit(0 if result['success'] else 1)
        else:
            # Default: Test both SageMaker and HTTP API
            # Try to get API URL from CloudFormation
            api_url = None
            try:
                cfn_client = boto3.client('cloudformation', region_name=args.region)
                stacks = cfn_client.describe_stacks(StackName="TextClassifierDistillationStack")
                if stacks['Stacks']:
                    outputs = stacks['Stacks'][0].get('Outputs', [])
                    for output in outputs:
                        if output['OutputKey'] == 'ApiUrl':
                            api_url = output['OutputValue']
                            break
            except Exception:
                pass

            if api_url:
                # Run both modes
                console.print(f"\n[bold magenta2]Running comparative test: SageMaker vs HTTP API[/bold magenta2]\n")

                # Test SageMaker direct
                console.print("[bold cyan]═══ Testing SageMaker Direct ═══[/bold cyan]")
                result_sagemaker = test_endpoint_evaluation(
                    endpoint_name=args.endpoint_name,
                    region=args.region,
                    api_url=None,
                    training_metrics=training_metrics
                )

                console.print(f"\n[bold cyan]═══ Testing HTTP API ═══[/bold cyan]")
                result_http = test_endpoint_evaluation(
                    endpoint_name=args.endpoint_name,
                    region=args.region,
                    api_url=api_url,
                    training_metrics=training_metrics
                )

                # Comparative summary
                console.print(f"\n[bold magenta2]Comparative Summary[/bold magenta2]")
                console.print(f"[dim]{'─' * 60}[/dim]\n")
                console.print(f"[cyan]SageMaker Direct:[/cyan]")
                console.print(f"  Average response time: {result_sagemaker['avg_response_time_ms']:.0f}ms")
                console.print(f"  Tests performed: {result_sagemaker['total_tests']}")
                console.print()
                console.print(f"[cyan]HTTP API:[/cyan]")
                console.print(f"  Average response time: {result_http['avg_response_time_ms']:.0f}ms")
                console.print(f"  Tests performed: {result_http['total_tests']}")
                console.print(f"  Overhead: +{result_http['avg_response_time_ms'] - result_sagemaker['avg_response_time_ms']:.0f}ms ({((result_http['avg_response_time_ms'] / result_sagemaker['avg_response_time_ms']) - 1) * 100:.1f}%)")
                console.print()

                sys.exit(0 if (result_sagemaker['success'] and result_http['success']) else 1)
            else:
                # No API URL found - just test SageMaker
                result = test_endpoint_evaluation(
                    endpoint_name=args.endpoint_name,
                    region=args.region,
                    api_url=None,
                    training_metrics=training_metrics
                )
                sys.exit(0 if result['success'] else 1)


if __name__ == "__main__":
    main()
