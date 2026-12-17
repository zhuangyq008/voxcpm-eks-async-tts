import { RemovalPolicy, Stack } from 'aws-cdk-lib';
import * as apigw from 'aws-cdk-lib/aws-apigateway';
import * as apigwv2 from 'aws-cdk-lib/aws-apigatewayv2';
import { HttpIamAuthorizer } from 'aws-cdk-lib/aws-apigatewayv2-authorizers';
import { HttpLambdaIntegration } from 'aws-cdk-lib/aws-apigatewayv2-integrations';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as logs from 'aws-cdk-lib/aws-logs';
import { Construct } from 'constructs';
import { PythonFn } from './python-fn';
import { Storage } from './storage';

export const DOWNLOAD_ROUTE = 'GET /dl/{job_id}/{token}';

export interface ApiProps {
  readonly storage: Storage;
  /** Stage-wide default (IAM-authenticated job routes). */
  readonly rateLimit?: number;
  readonly burstLimit?: number;
  /** Tighter limit for the unauthenticated e-mail download route so it cannot starve the job routes. */
  readonly downloadRateLimit?: number;
  readonly downloadBurstLimit?: number;
}

/** HTTP API: POST /jobs, GET /jobs/{job_id} (IAM auth) and GET /dl/{job_id}/{token} (per-job download token). */
export class Api extends Construct {
  readonly httpApi: apigwv2.HttpApi;
  readonly url: string;

  constructor(scope: Construct, id: string, props: ApiProps) {
    super(scope, id);
    const { storage } = props;
    const env = {
      TABLE_NAME: storage.table.tableName,
      QUEUE_URL: storage.queue.queueUrl,
      BUCKET_NAME: storage.bucket.bucketName,
    };
    const table = storage.table.tableArn;

    const submit = new PythonFn(this, 'Submit', {
      handler: 'mkv_lambdas.submit.handler',
      environment: env,
      statements: [
        new iam.PolicyStatement({ actions: ['dynamodb:PutItem', 'dynamodb:UpdateItem'], resources: [table] }),
        new iam.PolicyStatement({ actions: ['sqs:SendMessage'], resources: [storage.queue.queueArn] }),
      ],
    });
    const status = new PythonFn(this, 'Status', {
      handler: 'mkv_lambdas.status.handler',
      environment: env,
      statements: [new iam.PolicyStatement({ actions: ['dynamodb:GetItem'], resources: [table] })],
    });
    const download = new PythonFn(this, 'Download', {
      handler: 'mkv_lambdas.download.handler',
      environment: env,
      statements: [
        new iam.PolicyStatement({ actions: ['dynamodb:GetItem'], resources: [table] }),
        new iam.PolicyStatement({ actions: ['s3:GetObject'], resources: [storage.bucket.arnForObjects('outputs/*')] }),
      ],
    });

    this.httpApi = new apigwv2.HttpApi(this, 'HttpApi', {
      apiName: 'make-your-voice',
      description: 'Async VoxCPM2 TTS job API',
      createDefaultStage: false,
      // No CORS: the only client is the CLI.
    });
    const accessLogs = new logs.LogGroup(this, 'AccessLogs', {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    // NB: construct id must not be 'Default' — CDK drops 'Default' from logical IDs (collides with the API).
    const stage = this.httpApi.addStage('DefaultStage', {
      stageName: '$default',
      autoDeploy: true,
      throttle: { rateLimit: props.rateLimit ?? 5, burstLimit: props.burstLimit ?? 10 },
      accessLogSettings: {
        destination: new apigwv2.LogGroupLogDestination(accessLogs),
        // routeKey (template), never the raw path: keeps download tokens out of the logs.
        format: apigw.AccessLogFormat.custom(
          JSON.stringify({
            requestId: '$context.requestId',
            ip: '$context.identity.sourceIp',
            caller: '$context.identity.userArn',
            requestTime: '$context.requestTime',
            routeKey: '$context.routeKey',
            status: '$context.status',
            responseLength: '$context.responseLength',
            integrationLatency: '$context.integrationLatency',
          }),
        ),
      },
    });
    (stage.node.defaultChild as apigwv2.CfnStage).addPropertyOverride('RouteSettings', {
      [DOWNLOAD_ROUTE]: {
        ThrottlingRateLimit: props.downloadRateLimit ?? 1,
        ThrottlingBurstLimit: props.downloadBurstLimit ?? 3,
      },
    });

    const iamAuth = new HttpIamAuthorizer();
    this.httpApi.addRoutes({
      path: '/jobs',
      methods: [apigwv2.HttpMethod.POST],
      integration: new HttpLambdaIntegration('SubmitInt', submit.fn),
      authorizer: iamAuth,
    });
    this.httpApi.addRoutes({
      path: '/jobs/{job_id}',
      methods: [apigwv2.HttpMethod.GET],
      integration: new HttpLambdaIntegration('StatusInt', status.fn),
      authorizer: iamAuth,
    });
    const dlRoutes = this.httpApi.addRoutes({
      path: '/dl/{job_id}/{token}',
      methods: [apigwv2.HttpMethod.GET],
      integration: new HttpLambdaIntegration('DownloadInt', download.fn),
      // Opened from an e-mail client: authorised by a per-job 256-bit token (sha256 in DynamoDB, 3-day expiry).
    });
    // Route settings refer to the route key, so the route must exist before the stage update.
    dlRoutes.forEach((r) => stage.node.addDependency(r));

    this.url = `https://${this.httpApi.apiId}.execute-api.${Stack.of(this).region}.${Stack.of(this).urlSuffix}`;
  }
}
