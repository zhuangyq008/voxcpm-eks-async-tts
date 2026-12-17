import os

import boto3
import pytest
from moto import mock_aws

REGION = "ap-southeast-5"
BUCKET = "mkv-test-bucket"
TABLE = "mkv-jobs"
QUEUE = "mkv-jobs"


@pytest.fixture(autouse=True)
def _aws_env(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("AWS_REGION", REGION)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_PROFILE", raising=False)


@pytest.fixture
def aws():
    """Moto-backed AWS resources mirroring the CDK stack."""
    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name=REGION)
        table = ddb.create_table(
            TableName=TABLE,
            KeySchema=[{"AttributeName": "job_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "job_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        sqs = boto3.client("sqs", region_name=REGION)
        queue_url = sqs.create_queue(QueueName=QUEUE)["QueueUrl"]
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        sns = boto3.client("sns", region_name=REGION)
        topic_arn = sns.create_topic(Name="mkv-notify")["TopicArn"]
        env = {
            "TABLE_NAME": TABLE,
            "QUEUE_URL": queue_url,
            "BUCKET_NAME": BUCKET,
            "TOPIC_ARN": topic_arn,
        }
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            yield {"table": table, "sqs": sqs, "queue_url": queue_url, "s3": s3, "sns": sns, **env}
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
