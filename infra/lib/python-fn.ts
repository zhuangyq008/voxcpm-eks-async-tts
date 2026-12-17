import * as path from 'path';
import { Duration, RemovalPolicy } from 'aws-cdk-lib';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import { Construct } from 'constructs';

const SRC_DIR = path.join(__dirname, '..', '..', 'src');

export interface PythonFnProps {
  readonly handler: string;
  readonly environment: Record<string, string>;
  readonly statements: iam.PolicyStatement[];
  readonly timeout?: Duration;
}

/**
 * Python Lambda (src/mkv_common + src/mkv_lambdas only) with its own log group and an explicit least-privilege
 * role — avoids the AWSLambdaBasicExecutionRole managed policy (logs:* on *).
 */
export class PythonFn extends Construct {
  readonly fn: lambda.Function;
  readonly role: iam.Role;

  constructor(scope: Construct, id: string, props: PythonFnProps) {
    super(scope, id);
    const logGroup = new logs.LogGroup(this, 'Logs', {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: RemovalPolicy.DESTROY,
    });
    this.role = new iam.Role(this, 'Role', { assumedBy: new iam.ServicePrincipal('lambda.amazonaws.com') });
    props.statements.forEach((s) => this.role.addToPolicy(s));
    this.role.addToPolicy(
      new iam.PolicyStatement({
        actions: ['logs:CreateLogStream', 'logs:PutLogEvents'],
        resources: [logGroup.logGroupArn, `${logGroup.logGroupArn}:log-stream:*`],
      }),
    );
    this.fn = new lambda.Function(this, 'Fn', {
      runtime: lambda.Runtime.PYTHON_3_15,
      architecture: lambda.Architecture.ARM_64,
      handler: props.handler,
      code: lambda.Code.fromAsset(SRC_DIR, { exclude: ['mkv_worker', 'mkv_cli', '**/__pycache__', '*.pyc'] }),
      memorySize: 256,
      timeout: props.timeout ?? Duration.seconds(10),
      environment: props.environment,
      role: this.role,
      logGroup,
    });
  }
}
