# automated-ml-pipeline-aws (first test version)

Very small end-to-end test pipeline for fraud detection using:
- Amazon S3 for raw + processed data + model artifacts
- AWS Lambda for orchestration and post-training deployment
- Amazon SageMaker for XGBoost training and endpoint hosting

## Flow
1. Upload `raw/*.csv` to S3.
2. `OrchestratorFunction` Lambda is triggered:
   - reads CSV from S3,
   - creates train/validation/test splits,
   - writes split files to `processed/...` in S3,
   - starts SageMaker XGBoost training job.
3. On training `Completed`, EventBridge invokes `PostTrainingFunction` Lambda:
   - checks final AUC metric (if present),
   - approves/rejects with threshold,
   - creates/updates SageMaker endpoint for inference.

## Repo layout
- `template.yaml`: SAM stack definition
- `src/orchestrator/app.py`: preprocess + start training
- `src/post_training/app.py`: evaluate + deploy/update endpoint
- `data/fraud_sample.csv`: tiny sample dataset

## Prerequisites
- AWS CLI configured with credentials
- SAM CLI installed
- An existing S3 bucket in the same AWS region as deployment

## Deploy
```bash
sam build
sam deploy --guided
```

When prompted, set:
- `DataBucketName` to your existing bucket
- `SageMakerEndpointName` (or keep default)
- `ApprovalAUCThreshold` (default `0.6`)

## Quick test
1. Upload sample data:
```bash
aws s3 cp data/fraud_sample.csv s3://<YOUR_BUCKET>/raw/fraud_sample.csv
```
2. Check logs for `OrchestratorFunction` and `PostTrainingFunction` in CloudWatch.
3. Watch SageMaker resources:
```bash
aws sagemaker list-training-jobs --name-contains fraud-ml-test
aws sagemaker describe-endpoint --endpoint-name fraud-xgb-endpoint-test
```

## Notes for this first test
- This version is intentionally simple and optimized for a first successful run.
- Preprocessing assumes a small CSV and binary label in `is_fraud` (falls back to last column if missing).
- Endpoint deployment happens on each successful completed training job.
- No CI/CD, model registry, feature store, or advanced monitoring yet.
