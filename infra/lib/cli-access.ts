import { Stack } from 'aws-cdk-lib';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Construct } from 'constructs';
import { Api } from './api';
import { Storage } from './storage';

export interface CliAccessProps {
  readonly api: Api;
  readonly storage: Storage;
}

/**
 * Least-privilege managed policy for the `mkv` CLI. Attach it to the IAM user / role used on a laptop.
 *
 * - execute-api:Invoke on POST /jobs and GET /jobs/{id} (SigV4; the /dl route is token-based)
 * - cloudformation:DescribeStacks on this stack (`mkv configure` discovers ApiUrl / BucketName)
 * - S3: stage uploads, read results and voice profiles (not the reference audio), edit a voice transcript
 */
export class CliAccess extends Construct {
  readonly policy: iam.ManagedPolicy;

  constructor(scope: Construct, id: string, props: CliAccessProps) {
    super(scope, id);
    const { api, storage } = props;
    const bucket = storage.bucket;
    const stack = Stack.of(this);

    this.policy = new iam.ManagedPolicy(this, 'Policy', {
      managedPolicyName: 'mkv-cli-access',
      description: 'voxcpm-eks-async-tts CLI: submit jobs, stage uploads, fetch results',
      statements: [
        new iam.PolicyStatement({
          actions: ['execute-api:Invoke'],
          resources: [api.httpApi.arnForExecuteApi('POST', '/jobs', '$default')],
        }),
        new iam.PolicyStatement({
          actions: ['execute-api:Invoke'],
          resources: [api.httpApi.arnForExecuteApi('GET', '/jobs/*', '$default')],
        }),
        new iam.PolicyStatement({
          actions: ['cloudformation:DescribeStacks'],
          resources: [stack.stackId],
        }),
        new iam.PolicyStatement({
          actions: ['s3:ListBucket'],
          resources: [bucket.bucketArn],
          conditions: { StringEquals: { 's3:prefix': 'voices/' } },
        }),
        new iam.PolicyStatement({
          actions: ['s3:GetObject'],
          resources: [bucket.arnForObjects('outputs/*'), bucket.arnForObjects('voices/*/profile.json')],
        }),
        new iam.PolicyStatement({
          actions: ['s3:PutObject'],
          resources: [bucket.arnForObjects('uploads/*'), bucket.arnForObjects('voices/*/profile.json')],
        }),
      ],
    });
  }
}
