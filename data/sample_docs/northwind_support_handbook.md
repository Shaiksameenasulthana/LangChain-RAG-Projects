# Northwind Cloud Support Handbook (fictional sample document)

This handbook is an invented example used to demonstrate the document Q&A pipeline.
Northwind Cloud is not a real company.

## Refunds and cancellations

Customers may request a full refund within 30 days of the initial purchase of any annual plan.
Monthly plans are not refundable, but they can be cancelled at any time and remain active until
the end of the billing period. Refunds are issued to the original payment method within 7
business days. Enterprise contracts follow the terms in their signed agreement instead.

## Support hours and channels

Standard support is available Monday to Friday, 9:00 to 18:00 UTC, through email and the in-app
chat widget. Premium customers also receive 24/7 phone support on the dedicated line. The target
first-response time is 4 business hours for Standard plans and 30 minutes for Premium plans.

## Severity levels

- Severity 1: the production service is completely unavailable. Response within 30 minutes,
  with updates every hour until resolved.
- Severity 2: a major feature is degraded but a workaround exists. Response within 2 hours.
- Severity 3: a minor issue or a general question. Response within 1 business day.

## Data retention and security

Customer data is encrypted at rest using AES-256 and in transit using TLS 1.3. Backups are taken
every 6 hours and retained for 35 days. After an account is closed, customer data is permanently
deleted within 90 days. Northwind Cloud completes an independent security audit once a year.

## Account limits

The Starter plan includes 3 team members and 10 GB of storage. The Growth plan includes 25 team
members and 500 GB of storage. Additional storage can be purchased in 100 GB blocks. API requests
are limited to 600 per minute per workspace; requests above the limit receive an HTTP 429 response.

## Escalation

If a ticket has not received a response within its target time, customers can escalate it by
replying with the word ESCALATE. Escalated tickets are reviewed by the on-call support manager.
