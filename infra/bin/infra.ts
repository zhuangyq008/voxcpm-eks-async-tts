#!/usr/bin/env node
import { App, Validations } from 'aws-cdk-lib';
import { AwsSolutionsChecks } from 'cdk-nag';
import { MakeYourVoiceStack } from '../lib/make-your-voice-stack';

const app = new App();
// Values come from CDK context (cdk.json / `-c key=value`), falling back to an environment variable.
// The notification e-mail is deliberately not committed: pass `-c notifyEmail=...` or set MKV_NOTIFY_EMAIL.
const ctx = (key: string, envVar?: string): string => {
  const value: unknown = app.node.tryGetContext(key) ?? (envVar ? process.env[envVar] : undefined);
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`missing CDK context: ${key}${envVar ? ` (or env ${envVar})` : ''}`);
  }
  return value;
};

new MakeYourVoiceStack(app, 'MakeYourVoice', {
  env: { account: process.env.CDK_DEFAULT_ACCOUNT, region: 'ap-southeast-5' },
  clusterName: ctx('clusterName'),
  namespace: ctx('k8sNamespace'),
  notifyEmail: ctx('notifyEmail', 'MKV_NOTIFY_EMAIL'),
  description: 'voxcpm-eks-async-tts: async VoxCPM2 TTS on EKS (Karpenter + KEDA, SNS e-mail)',
});

Validations.of(app).addPlugins(new AwsSolutionsChecks(app, { verbose: true }));
