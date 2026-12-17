import { Stack } from 'aws-cdk-lib';
import * as eks from 'aws-cdk-lib/aws-eks';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Construct } from 'constructs';
import { Storage } from './storage';

export interface PodIdentityProps {
  readonly clusterName: string;
  readonly namespace: string;
  readonly workerServiceAccount: string;
  readonly storage: Storage;
}

/** EKS Pod Identity roles for the GPU worker and for KEDA's SQS scaler (least privilege, no wildcard actions). */
export class PodIdentity extends Construct {
  readonly workerRole: iam.Role;
  readonly kedaRole: iam.Role;

  constructor(scope: Construct, id: string, props: PodIdentityProps) {
    super(scope, id);
    const { account, region } = Stack.of(this);
    const clusterArn = `arn:aws:eks:${region}:${account}:cluster/${props.clusterName}`;
    const { bucket, queue, dlq, table, topic } = props.storage;

    this.workerRole = new iam.Role(this, 'WorkerRole', {
      description: 'make-your-voice tts-worker (EKS Pod Identity)',
      assumedBy: podsPrincipal(account, clusterArn),
    });
    const worker = [
      // Unconditional ListBucket so GetObject on a missing key returns 404 (not 403) — voices/compile-cache probes.
      new iam.PolicyStatement({ actions: ['s3:ListBucket'], resources: [bucket.bucketArn] }),
      new iam.PolicyStatement({
        actions: ['s3:GetObject'],
        resources: ['models/*', 'voices/*', 'uploads/*', 'compile-cache/*'].map((p) => bucket.arnForObjects(p)),
      }),
      // compile-cache-staging/ only: a worker can never overwrite the trusted compile-cache/ that later workers load.
      new iam.PolicyStatement({
        actions: ['s3:PutObject'],
        resources: ['outputs/*', 'voices/*', 'compile-cache-staging/*'].map((p) => bucket.arnForObjects(p)),
      }),
      new iam.PolicyStatement({
        actions: ['sqs:ReceiveMessage', 'sqs:DeleteMessage', 'sqs:ChangeMessageVisibility', 'sqs:GetQueueAttributes'],
        resources: [queue.queueArn],
      }),
      new iam.PolicyStatement({ actions: ['sqs:SendMessage'], resources: [dlq.queueArn] }),
      new iam.PolicyStatement({ actions: ['dynamodb:GetItem', 'dynamodb:UpdateItem'], resources: [table.tableArn] }),
      new iam.PolicyStatement({ actions: ['sns:Publish'], resources: [topic.topicArn] }),
    ];
    worker.forEach((s) => this.workerRole.addToPolicy(withPodTags(s, props.namespace, props.workerServiceAccount)));

    this.kedaRole = new iam.Role(this, 'KedaRole', {
      description: 'KEDA operator: read mkv-jobs queue depth (EKS Pod Identity)',
      assumedBy: podsPrincipal(account, clusterArn),
    });
    this.kedaRole.addToPolicy(
      withPodTags(
        new iam.PolicyStatement({ actions: ['sqs:GetQueueAttributes'], resources: [queue.queueArn] }),
        'keda',
        'keda-operator',
      ),
    );

    new eks.CfnPodIdentityAssociation(this, 'WorkerAssoc', {
      clusterName: props.clusterName,
      namespace: props.namespace,
      serviceAccount: props.workerServiceAccount,
      roleArn: this.workerRole.roleArn,
    });
    new eks.CfnPodIdentityAssociation(this, 'KedaAssoc', {
      clusterName: props.clusterName,
      namespace: 'keda',
      serviceAccount: 'keda-operator',
      roleArn: this.kedaRole.roleArn,
    });
  }
}

/**
 * Pod Identity session tags pin each permission to the intended namespace/service account, so a stray association
 * created by another cluster tenant (with iam:PassRole) still cannot use these roles.
 */
function withPodTags(statement: iam.PolicyStatement, namespace: string, serviceAccount: string): iam.PolicyStatement {
  return new iam.PolicyStatement({
    actions: statement.actions,
    resources: statement.resources,
    conditions: {
      ...statement.conditions,
      StringEquals: {
        'aws:PrincipalTag/kubernetes-namespace': namespace,
        'aws:PrincipalTag/kubernetes-service-account': serviceAccount,
      },
    },
  });
}

function podsPrincipal(account: string, clusterArn: string): iam.IPrincipal {
  return new iam.SessionTagsPrincipal(
    new iam.PrincipalWithConditions(new iam.ServicePrincipal('pods.eks.amazonaws.com'), {
      StringEquals: { 'aws:SourceAccount': account },
      ArnEquals: { 'aws:SourceArn': clusterArn },
    }),
  );
}
