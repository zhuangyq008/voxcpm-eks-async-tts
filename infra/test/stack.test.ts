import { App, Validations } from 'aws-cdk-lib';
import { Match, Template } from 'aws-cdk-lib/assertions';
import { AwsSolutionsChecks } from 'cdk-nag';
import { MakeYourVoiceStack } from '../lib/make-your-voice-stack';

interface PolicyStatementJson {
  Action: string | string[];
  Resource: unknown;
  Effect: string;
}

const build = (email = 'me@example.com'): { app: App; stack: MakeYourVoiceStack; template: Template } => {
  const app = new App();
  const stack = new MakeYourVoiceStack(app, 'MakeYourVoice', {
    env: { account: '123456789012', region: 'ap-southeast-5' },
    clusterName: 'qwen-vl',
    namespace: 'make-your-voice',
    notifyEmail: email,
  });
  return { app, stack, template: Template.fromStack(stack) };
};

const allStatements = (template: Template): PolicyStatementJson[] =>
  Object.values(template.findResources('AWS::IAM::Policy')).flatMap(
    (p) => (p as { Properties: { PolicyDocument: { Statement: PolicyStatementJson[] } } }).Properties.PolicyDocument.Statement,
  );

describe('MakeYourVoiceStack', () => {
  const { template } = build();

  test('bucket blocks public access, enforces TLS and expires outputs', () => {
    template.hasResourceProperties('AWS::S3::Bucket', {
      PublicAccessBlockConfiguration: {
        BlockPublicAcls: true,
        BlockPublicPolicy: true,
        IgnorePublicAcls: true,
        RestrictPublicBuckets: true,
      },
      LifecycleConfiguration: {
        Rules: Match.arrayWith([Match.objectLike({ Prefix: 'outputs/', ExpirationInDays: 30 })]),
      },
    });
    template.hasResourceProperties('AWS::S3::BucketPolicy', {
      PolicyDocument: {
        Statement: Match.arrayWith([
          Match.objectLike({ Effect: 'Deny', Condition: { Bool: { 'aws:SecureTransport': 'false' } } }),
        ]),
      },
    });
  });

  test('queue is encrypted with a DLQ after 3 receives', () => {
    template.hasResourceProperties('AWS::SQS::Queue', {
      QueueName: 'mkv-jobs',
      SqsManagedSseEnabled: true,
      VisibilityTimeout: 900,
      RedrivePolicy: { maxReceiveCount: 3 },
    });
  });

  test('e-mail subscription to the encrypted topic', () => {
    template.hasResourceProperties('AWS::SNS::Subscription', { Protocol: 'email', Endpoint: 'me@example.com' });
    template.hasResourceProperties('AWS::SNS::Topic', { KmsMasterKeyId: Match.anyValue() });
  });

  test('job routes use IAM auth; only the download route is token-based', () => {
    const routes = Object.values(template.findResources('AWS::ApiGatewayV2::Route')).map(
      (r) => (r as { Properties: { RouteKey: string; AuthorizationType?: string } }).Properties,
    );
    const byKey = Object.fromEntries(routes.map((r) => [r.RouteKey, r.AuthorizationType ?? 'NONE']));
    expect(byKey).toEqual({
      'POST /jobs': 'AWS_IAM',
      'GET /jobs/{job_id}': 'AWS_IAM',
      'GET /dl/{job_id}/{token}': 'NONE',
    });
  });

  test('stage is throttled and logs access', () => {
    template.hasResourceProperties('AWS::ApiGatewayV2::Stage', {
      StageName: '$default',
      DefaultRouteSettings: { ThrottlingRateLimit: 5, ThrottlingBurstLimit: 10 },
      AccessLogSettings: Match.objectLike({ DestinationArn: Match.anyValue() }),
    });
  });

  test('no IAM statement uses wildcard actions or a bare "*" resource', () => {
    for (const s of allStatements(template)) {
      const actions = Array.isArray(s.Action) ? s.Action : [s.Action];
      actions.forEach((a) => expect(a).not.toMatch(/\*/));
      const resources = Array.isArray(s.Resource) ? s.Resource : [s.Resource];
      resources.forEach((r) => expect(r).not.toEqual('*'));
    }
  });

  test('lambdas do not use the AWS managed basic execution policy', () => {
    Object.values(template.findResources('AWS::IAM::Role')).forEach((role) => {
      expect((role as { Properties: { ManagedPolicyArns?: unknown } }).Properties.ManagedPolicyArns).toBeUndefined();
    });
  });

  test('pod identity roles trust only the qwen-vl cluster', () => {
    template.resourceCountIs('AWS::EKS::PodIdentityAssociation', 2);
    template.hasResourceProperties('AWS::EKS::PodIdentityAssociation', {
      ClusterName: 'qwen-vl',
      Namespace: 'make-your-voice',
      ServiceAccount: 'tts-worker',
    });
    template.hasResourceProperties('AWS::EKS::PodIdentityAssociation', { Namespace: 'keda', ServiceAccount: 'keda-operator' });
    template.hasResourceProperties('AWS::IAM::Role', {
      AssumeRolePolicyDocument: {
        Statement: Match.arrayWith([
          Match.objectLike({
            Action: ['sts:AssumeRole', 'sts:TagSession'],
            Principal: { Service: 'pods.eks.amazonaws.com' },
            Condition: {
              StringEquals: { 'aws:SourceAccount': '123456789012' },
              ArnEquals: { 'aws:SourceArn': 'arn:aws:eks:ap-southeast-5:123456789012:cluster/qwen-vl' },
            },
          }),
        ]),
      },
    });
  });

  test('KEDA role can only read queue attributes', () => {
    const keda = allStatements(template).filter((s) => {
      const actions = Array.isArray(s.Action) ? s.Action : [s.Action];
      return actions.length === 1 && actions[0] === 'sqs:GetQueueAttributes';
    });
    expect(keda.length).toBe(1);
  });

  test('download route has its own tighter throttle', () => {
    template.hasResourceProperties('AWS::ApiGatewayV2::Stage', {
      RouteSettings: { 'GET /dl/{job_id}/{token}': { ThrottlingRateLimit: 1, ThrottlingBurstLimit: 3 } },
    });
  });

  test('access logs record the route template, never the raw path (tokens stay out of logs)', () => {
    const stage = Object.values(template.findResources('AWS::ApiGatewayV2::Stage'))[0] as {
      Properties: { AccessLogSettings: { Format: string } };
    };
    const format = stage.Properties.AccessLogSettings.Format;
    expect(format).toContain('$context.routeKey');
    expect(format).not.toMatch(/\$context\.(path|resourcePath)/);
  });

  test('DLQ is consumed by a handler with partial batch failure reporting', () => {
    template.hasResourceProperties('AWS::Lambda::EventSourceMapping', {
      FunctionResponseTypes: ['ReportBatchItemFailures'],
    });
    template.hasResourceProperties('AWS::Lambda::Function', { Handler: 'mkv_lambdas.dlq.handler', Runtime: 'python3.15' });
  });

  test('worker can only write the compile-cache staging prefix', () => {
    const puts = allStatements(template).filter((s) => s.Action === 's3:PutObject');
    const rendered = JSON.stringify(puts);
    expect(rendered).toContain('compile-cache-staging/*');
    expect(rendered).not.toMatch(/"\/compile-cache\/\*"/);
  });

  test('pod identity permissions are pinned to namespace + service account session tags', () => {
    const tagged = allStatements(template).filter(
      (s) => JSON.stringify(s).includes('aws:PrincipalTag/kubernetes-service-account'),
    );
    const accounts = new Set(
      tagged.map(
        (s) =>
          (s as unknown as { Condition: { StringEquals: Record<string, string> } }).Condition.StringEquals[
            'aws:PrincipalTag/kubernetes-service-account'
          ],
      ),
    );
    expect(accounts).toEqual(new Set(['tts-worker', 'keda-operator']));
    expect(tagged.length).toBe(8); // 7 worker statements + 1 KEDA statement
  });

  test('CLI access policy grants only the client-side calls', () => {
    const policies = template.findResources('AWS::IAM::ManagedPolicy');
    const cli = Object.values(policies).find(
      (p) => (p as { Properties: { ManagedPolicyName?: string } }).Properties.ManagedPolicyName === 'mkv-cli-access',
    ) as { Properties: { PolicyDocument: { Statement: Array<{ Action: string | string[]; Resource: unknown }> } } };
    expect(cli).toBeDefined();
    const actions = cli.Properties.PolicyDocument.Statement.flatMap((s) => [s.Action].flat()).sort();
    expect(actions).toEqual(
      [
        'cloudformation:DescribeStacks',
        'execute-api:Invoke',
        'execute-api:Invoke',
        's3:GetObject',
        's3:ListBucket',
        's3:PutObject',
      ].sort(),
    );
    const rendered = JSON.stringify(cli.Properties.PolicyDocument);
    expect(rendered).toContain('/POST/jobs');
    expect(rendered).toContain('/GET/jobs/*');
    expect(rendered).toContain('uploads/*');
    expect(rendered).not.toContain('prompt.wav');
    expect(rendered).not.toMatch(/"voices\/\*"/); // no blanket read/list of voices/*
    expect(rendered).not.toMatch(/"Resource":"\*"/);
    template.hasOutput('CliPolicyArn', {});
  });

  test('ECR repository scans on push with immutable tags', () => {
    template.hasResourceProperties('AWS::ECR::Repository', {
      ImageScanningConfiguration: { ScanOnPush: true },
      ImageTagMutability: 'IMMUTABLE',
    });
  });

  test('rejects an invalid notify e-mail', () => {
    expect(() => build('not-an-email')).toThrow(/invalid notifyEmail/);
  });

  test('cdk-nag AwsSolutions reports no violations', () => {
    // Fresh app: Template.fromStack() would already have synthesized (and cached) the assembly without the plugin.
    const app = new App();
    new MakeYourVoiceStack(app, 'MakeYourVoice', {
      env: { account: '123456789012', region: 'ap-southeast-5' },
      clusterName: 'qwen-vl',
      namespace: 'make-your-voice',
      notifyEmail: 'me@example.com',
    });
    Validations.of(app).addPlugins(new AwsSolutionsChecks(app));
    expect(() => app.synth()).not.toThrow();
  });
});
