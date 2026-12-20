# Emergency response tracker

The existing event ID remains the incident identity. Successful Bolna requests register the returned execution ID against it in output/emergency_response.sqlite3. The request includes incident_id and response_collection_instructions in user_data.

## Configure the authorized demo agent

The local voice prompt now asks for acknowledgment, ambulance availability, explicit demonstration dispatch confirmation and recipient-reported ETA. To activate these instructions on the remotely hosted Bolna agent, append src/response_tracker.py PROMPT to its conversation prompt and reference the supplied response_collection_instructions. Local source edits alone do not update the remote agent.

In Bolna Extractions create category CCAI Response with these exact names:
- acknowledged, predefined yes/no/unknown
- ambulance_available, predefined yes/no/unknown
- dispatch_status, predefined pending/reported/en_route/arrived/unknown
- eta_minutes, numeric free-text, null when absent

Extract only explicit recipient statements about this demonstration. Answered or completed calls must not imply acknowledgment or dispatch. Use unknown for ambiguous responses. Never derive ETA from a map animation. Objective values are read from objective; ETA is read from subjective.

Configure a publicly reachable HTTPS endpoint forwarding to the local receiver at port 8504, path /bolna. Add header X-CCAI-Webhook-Secret matching CCAI_WEBHOOK_SECRET, at least 32 random characters. Save the agent. Use an authenticated HTTPS reverse proxy, limit requests and allow the documented Bolna egress addresses at the proxy. The receiver ignores forwarded-IP claims.

Run with the same Python environment as the dashboard:
python -m src.response_webhook

The receiver checks the shared header and fetches GET https://api.bolna.ai/executions/{id} using the server API key. Incoming body fields cannot directly set dispatch. The returned execution and agent must match a registered call. Updates are serialized in SQLite. Duplicate and older provider timestamps are ignored. Malformed, contradictory and unknown values are rejected. Transient API errors return 503.

No provider HMAC signature is assumed. Authenticity is established using the secret plus the authenticated provider API. A public URL and remote agent configuration are required before real callbacks work. Existing localhost-only setup cannot receive provider webhooks.

## Control room

Set CCAI_CONTROL_ROOM_SHA256 to the SHA-256 digest of a strong access password in the server environment or .env. Dashboard sign-in fails closed if missing. Only deploy behind HTTPS and network access controls. This beta uses a shared control-room password; per-user SSO, roles, rate limiting and session revocation are production work.

## Status semantics

The chronological tracker refreshes every five seconds while its page is open.
- completed records completion only
- acknowledged records explicit acknowledgment
- dispatch_pending records reported pending dispatch
- dispatch_reported records a recipient report
- unavailable records ambulance unavailability
- en_route and arrived are recipient-reported states
- no-answer, busy, failed and other provider outcomes remain distinct

Reported ETA is stored as supplied; no absolute arrival time or GPS is synthesized. Map animation stays a labeled simulation and does not update the response database.

## Testing and deployment limits

Run python -m unittest tests.test_response_tracker tests.test_dashboard.
Tests use temporary databases and simulated payloads; they never dial.
The registered call mapping applies to new accepted calls. Historical calls are not automatically imported.
Webhook deliveries before execution registration may need provider retry; reconciliation polling is not yet implemented.
The remote Bolna agent has not been edited by this implementation. Configure it before expecting structured responses.

Future production integrations include hospital dispatch APIs with contractual authentication and acknowledgment semantics, ambulance GPS telemetry, verified arrival events, operator SSO, retention controls and operational monitoring. Hospital staff can respond by phone and do not need dashboard accounts.

## Official references inspected

https://www.bolna.ai/docs/post-call/polling-call-status-webhooks
https://www.bolna.ai/docs/api-reference/executions/get_execution
https://www.bolna.ai/docs/prompting/using-extractions
