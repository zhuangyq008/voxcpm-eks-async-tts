import { Duration } from 'aws-cdk-lib';
import * as iam from 'aws-cdk-lib/aws-iam';
import { SqsEventSource } from 'aws-cdk-lib/aws-lambda-event-sources';
import { Construct } from 'constructs';
import { PythonFn } from './python-fn';
import { Storage } from './storage';

/**
 * Consumes the DLQ: jobs redriven by SQS (worker crashed mid-job MAX times) are marked FAILED and e-mailed,
 * so no job is left PENDING/RUNNING forever.
 */
export class DlqHandler extends Construct {
  constructor(scope: Construct, id: string, props: { storage: Storage }) {
    super(scope, id);
    const { storage } = props;
    const handler = new PythonFn(this, 'Handler', {
      handler: 'mkv_lambdas.dlq.handler',
      environment: { TABLE_NAME: storage.table.tableName, TOPIC_ARN: storage.topic.topicArn },
      timeout: Duration.seconds(30),
      statements: [
        new iam.PolicyStatement({ actions: ['dynamodb:UpdateItem'], resources: [storage.table.tableArn] }),
        new iam.PolicyStatement({ actions: ['sns:Publish'], resources: [storage.topic.topicArn] }),
      ],
    });
    handler.fn.addEventSource(
      new SqsEventSource(storage.dlq, { batchSize: 5, reportBatchItemFailures: true, maxConcurrency: 2 }),
    );
  }
}
