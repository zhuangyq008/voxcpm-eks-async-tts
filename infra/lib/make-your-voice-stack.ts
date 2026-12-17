import { CfnOutput, Stack, StackProps, Tags, Validations } from 'aws-cdk-lib';
import { Construct } from 'constructs';
import { Api } from './api';
import { CliAccess } from './cli-access';
import { DlqHandler } from './dlq-handler';
import { PodIdentity } from './pod-identity';
import { Storage } from './storage';

export interface MakeYourVoiceProps extends StackProps {
  readonly clusterName: string;
  readonly namespace: string;
  readonly notifyEmail: string;
}

export const WORKER_SERVICE_ACCOUNT = 'tts-worker';
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

export class MakeYourVoiceStack extends Stack {
  constructor(scope: Construct, id: string, props: MakeYourVoiceProps) {
    super(scope, id, props);
    if (!EMAIL_RE.test(props.notifyEmail)) {
      throw new Error(`invalid notifyEmail: ${props.notifyEmail}`);
    }
    Tags.of(this).add('project', 'make-your-voice');

    const storage = new Storage(this, 'Storage', { notifyEmail: props.notifyEmail });
    const api = new Api(this, 'Api', { storage });
    new DlqHandler(this, 'DlqHandler', { storage });
    const cli = new CliAccess(this, 'CliAccess', { api, storage });
    const identity = new PodIdentity(this, 'PodIdentity', {
      clusterName: props.clusterName,
      namespace: props.namespace,
      workerServiceAccount: WORKER_SERVICE_ACCOUNT,
      storage,
    });

    const outputs: Record<string, string> = {
      ApiUrl: api.url,
      BucketName: storage.bucket.bucketName,
      QueueUrl: storage.queue.queueUrl,
      DlqUrl: storage.dlq.queueUrl,
      TableName: storage.table.tableName,
      TopicArn: storage.topic.topicArn,
      RepositoryUri: storage.repository.repositoryUri,
      WorkerRoleArn: identity.workerRole.roleArn,
      KedaRoleArn: identity.kedaRole.roleArn,
      CliPolicyArn: cli.policy.managedPolicyArn,
    };
    Object.entries(outputs).forEach(([key, value]) => new CfnOutput(this, key, { value }));

    this.suppressNag(api, storage, cli);
  }

  /** cdk-nag acknowledgements (each with a justification). */
  private suppressNag(api: Api, storage: Storage, cli: CliAccess): void {
    Validations.of(cli.policy).acknowledge({
      id: 'AwsSolutions-IAM5',
      reason:
        'Object/route wildcards are prefix-scoped (uploads/*, outputs/*, voices/*, GET /jobs/{id}); no service-wide wildcard.',
    });
    Validations.of(storage.bucket).acknowledge({
      id: 'AwsSolutions-S1',
      reason:
        'Single-user PoC bucket: no public access, TLS-only, IAM-scoped prefixes. Object-level audit is out of scope; ' +
        'enable S3 server access logs or CloudTrail S3 data events before production use.',
    });
    Validations.of(api.httpApi).acknowledge({
      id: 'AwsSolutions-APIG4',
      reason:
        '/dl/{job_id}/{token} is opened from an e-mail client; it is authorised by a per-job 256-bit token ' +
        '(sha256 in DynamoDB, 3-day expiry, route-level throttle 1 rps). All other routes use IAM auth.',
    });
    Validations.of(this).acknowledge({
      id: 'AwsSolutions-IAM5',
      reason:
        'Object-level ARNs are scoped to fixed key prefixes (models/, voices/, uploads/, outputs/, compile-cache/) ' +
        'and Lambda log streams of a single log group; no wildcard actions are used.',
    });
  }
}
