import os
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

sm = boto3.client("sagemaker")


def _extract_auc(training_description):
    metrics = training_description.get("FinalMetricDataList", [])
    for m in metrics:
        name = m.get("MetricName", "").lower()
        if "auc" in name:
            return float(m["Value"])
    return None


def _endpoint_exists(endpoint_name):
    try:
        sm.describe_endpoint(EndpointName=endpoint_name)
        return True
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code")
        if code == "ValidationException":
            return False
        raise


def lambda_handler(event, context):
    detail = event.get("detail", {})
    training_job_name = detail.get("TrainingJobName")

    if not training_job_name:
        return {"message": "No training job found in event"}

    desc = sm.describe_training_job(TrainingJobName=training_job_name)

    auc = _extract_auc(desc)
    threshold = float(os.getenv("APPROVAL_AUC_THRESHOLD", "0.6"))

    if auc is not None and auc < threshold:
        return {
            "message": "Model rejected: AUC below threshold",
            "training_job_name": training_job_name,
            "auc": auc,
            "threshold": threshold,
        }

    model_data_url = desc["ModelArtifacts"]["S3ModelArtifacts"]
    role_arn = os.environ["SAGEMAKER_EXECUTION_ROLE_ARN"]
    image_uri = os.environ["XGB_IMAGE_URI"]
    endpoint_name = os.environ["ENDPOINT_NAME"]

    suffix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    model_name = f"{training_job_name}-model-{suffix}"[-63:]
    endpoint_config_name = f"{training_job_name}-cfg-{suffix}"[-63:]

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data_url,
        },
        ExecutionRoleArn=role_arn,
    )

    sm.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InstanceType": "ml.m5.large",
                "InitialInstanceCount": 1,
                "InitialVariantWeight": 1.0,
            }
        ],
    )

    if _endpoint_exists(endpoint_name):
        sm.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        action = "updated"
    else:
        sm.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        action = "created"

    return {
        "message": f"Endpoint {action}",
        "training_job_name": training_job_name,
        "auc": auc,
        "threshold": threshold,
        "model_name": model_name,
        "endpoint_config_name": endpoint_config_name,
        "endpoint_name": endpoint_name,
    }
