import { Duration, RemovalPolicy, Stack } from 'aws-cdk-lib';
import * as dynamodb from 'aws-cdk-lib/aws-dynamodb';
import * as ecr from 'aws-cdk-lib/aws-ecr';
import * as kms from 'aws-cdk-lib/aws-kms';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as sns from 'aws-cdk-lib/aws-sns';
import * as subs from 'aws-cdk-lib/aws-sns-subscriptions';
import * as sqs from 'aws-cdk-lib/aws-sqs';
import { Construct } from 'constructs';

export interface StorageProps {
  readonly notifyEmail: string;
  /** Must exceed the worst-case processing time of one job. */
  readonly visibilityTimeout?: Duration;
}

/** Data plane: S3 (weights/voices/outputs), SQS (+DLQ), DynamoDB (job state), SNS (e-mail), ECR (worker image). */
export class Storage extends Construct {
  readonly bucket: s3.Bucket;
  readonly queue: sqs.Queue;
  readonly dlq: sqs.Queue;
  readonly table: dynamodb.TableV2;
  readonly topic: sns.Topic;
  readonly repository: ecr.Repository;

  constructor(scope: Construct, id: string, props: StorageProps) {
    super(scope, id);
    const { account } = Stack.of(this);

    this.bucket = new s3.Bucket(this, 'Bucket', {
      bucketName: `make-your-voice-${account}-apse5`,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      enforceSSL: true,
      minimumTLSVersion: 1.2,
      objectOwnership: s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
      removalPolicy: RemovalPolicy.RETAIN, // holds the user's voice data
      lifecycleRules: [
        { id: 'expire-outputs', prefix: 'outputs/', expiration: Duration.days(30) },
        { id: 'expire-uploads', prefix: 'uploads/', expiration: Duration.days(30) },
        { id: 'expire-compile-cache-staging', prefix: 'compile-cache-staging/', expiration: Duration.days(14) },
        { id: 'abort-mpu', abortIncompleteMultipartUploadAfter: Duration.days(1) },
      ],
    });

    this.dlq = new sqs.Queue(this, 'Dlq', {
      queueName: 'mkv-jobs-dlq',
      encryption: sqs.QueueEncryption.SQS_MANAGED,
      enforceSSL: true,
      retentionPeriod: Duration.days(14),
      removalPolicy: RemovalPolicy.DESTROY,
    });
    this.queue = new sqs.Queue(this, 'Queue', {
      queueName: 'mkv-jobs',
      encryption: sqs.QueueEncryption.SQS_MANAGED,
      enforceSSL: true,
      visibilityTimeout: props.visibilityTimeout ?? Duration.minutes(15),
      retentionPeriod: Duration.days(4),
      receiveMessageWaitTime: Duration.seconds(20),
      deadLetterQueue: { queue: this.dlq, maxReceiveCount: 3 },
      removalPolicy: RemovalPolicy.DESTROY,
    });

    this.table = new dynamodb.TableV2(this, 'Jobs', {
      tableName: 'mkv-jobs',
      partitionKey: { name: 'job_id', type: dynamodb.AttributeType.STRING },
      billing: dynamodb.Billing.onDemand(),
      timeToLiveAttribute: 'ttl',
      pointInTimeRecoverySpecification: { pointInTimeRecoveryEnabled: true },
      removalPolicy: RemovalPolicy.DESTROY,
    });

    this.topic = new sns.Topic(this, 'Notify', {
      topicName: 'mkv-notify',
      displayName: 'make-your-voice',
      enforceSSL: true,
      masterKey: kms.Alias.fromAliasName(this, 'SnsKey', 'alias/aws/sns'),
    });
    this.topic.addSubscription(new subs.EmailSubscription(props.notifyEmail));

    this.repository = new ecr.Repository(this, 'WorkerRepo', {
      repositoryName: 'make-your-voice/tts-worker',
      imageScanOnPush: true,
      imageTagMutability: ecr.TagMutability.IMMUTABLE,
      encryption: ecr.RepositoryEncryption.AES_256,
      lifecycleRules: [{ description: 'keep last 5 images', maxImageCount: 5 }],
      removalPolicy: RemovalPolicy.RETAIN,
    });
  }
}
