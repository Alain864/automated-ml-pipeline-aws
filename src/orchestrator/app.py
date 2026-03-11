import csv
import io
import json
import os
import random
import urllib.parse
from datetime import datetime, timezone

import boto3

s3 = boto3.client("s3")
sm = boto3.client("sagemaker")


def _parse_s3_event(event):
    record = event["Records"][0]
    bucket = record["s3"]["bucket"]["name"]
    key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
    return bucket, key


def _split_csv(raw_csv_bytes, label_column="is_fraud"):
    body = raw_csv_bytes.decode("utf-8")
    reader = csv.DictReader(io.StringIO(body))
    rows = list(reader)

    if not rows:
        raise ValueError("Input CSV is empty")

    if label_column not in rows[0]:
        label_column = list(rows[0].keys())[-1]

    feature_columns = [c for c in rows[0].keys() if c != label_column]

    # Keep deterministic split for a predictable first test.
    rng = random.Random(42)
    rng.shuffle(rows)

    n_total = len(rows)
    n_train = int(n_total * 0.7)
    n_validation = int(n_total * 0.15)

    train_rows = rows[:n_train]
    validation_rows = rows[n_train:n_train + n_validation]
    test_rows = rows[n_train + n_validation:]

    def to_xgb_csv(partition_rows):
        output = io.StringIO()
        writer = csv.writer(output)
        for row in partition_rows:
            ordered = [row[label_column]] + [row[col] for col in feature_columns]
            writer.writerow(ordered)
        return output.getvalue().encode("utf-8")

    return {
        "train": to_xgb_csv(train_rows),
        "validation": to_xgb_csv(validation_rows),
        "test": to_xgb_csv(test_rows),
        "feature_columns": feature_columns,
        "label_column": label_column,
    }


def _put_object(bucket, key, content):
    s3.put_object(Bucket=bucket, Key=key, Body=content)


def lambda_handler(event, context):
    bucket, key = _parse_s3_event(event)

    if not key.startswith("raw/"):
        return {"message": f"Ignoring non-raw key: {key}"}

    raw_obj = s3.get_object(Bucket=bucket, Key=key)
    split = _split_csv(raw_obj["Body"].read(), label_column=os.getenv("LABEL_COLUMN", "is_fraud"))

    dataset_name = os.path.basename(key).replace(".csv", "")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    train_key = f"processed/{dataset_name}/{timestamp}/train/train.csv"
    val_key = f"processed/{dataset_name}/{timestamp}/validation/validation.csv"
    test_key = f"processed/{dataset_name}/{timestamp}/test/test.csv"
    meta_key = f"processed/{dataset_name}/{timestamp}/metadata.json"

    _put_object(bucket, train_key, split["train"])
    _put_object(bucket, val_key, split["validation"])
    _put_object(bucket, test_key, split["test"])
    _put_object(
        bucket,
        meta_key,
        json.dumps(
            {
                "label_column": split["label_column"],
                "feature_columns": split["feature_columns"],
                "source_key": key,
            }
        ).encode("utf-8"),
    )

    project_name = os.getenv("PROJECT_NAME", "fraud-ml-test")
    training_job_name = f"{project_name}-xgb-{timestamp}"[:63]

    image_uri = os.environ["XGB_IMAGE_URI"]
    role_arn = os.environ["SAGEMAKER_EXECUTION_ROLE_ARN"]
    output_path = f"s3://{bucket}/artifacts/{dataset_name}/{timestamp}/"

    sm.create_training_job(
        TrainingJobName=training_job_name,
        AlgorithmSpecification={
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        RoleArn=role_arn,
        InputDataConfig=[
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{bucket}/processed/{dataset_name}/{timestamp}/train/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
            {
                "ChannelName": "validation",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{bucket}/processed/{dataset_name}/{timestamp}/validation/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
        ],
        OutputDataConfig={"S3OutputPath": output_path},
        ResourceConfig={
            "InstanceType": os.getenv("TRAIN_INSTANCE_TYPE", "ml.m5.large"),
            "InstanceCount": int(os.getenv("TRAIN_INSTANCE_COUNT", "1")),
            "VolumeSizeInGB": 20,
        },
        StoppingCondition={"MaxRuntimeInSeconds": 3600},
        HyperParameters={
            "objective": "binary:logistic",
            "num_round": "50",
            "max_depth": "5",
            "eta": "0.2",
            "subsample": "0.8",
            "eval_metric": "auc",
        },
        Tags=[
            {"Key": "Project", "Value": project_name},
            {"Key": "Dataset", "Value": dataset_name},
            {"Key": "PipelineStage", "Value": "first-test"},
        ],
    )

    return {
        "message": "Started training job",
        "training_job_name": training_job_name,
        "train_data": f"s3://{bucket}/{train_key}",
        "validation_data": f"s3://{bucket}/{val_key}",
        "test_data": f"s3://{bucket}/{test_key}",
    }
