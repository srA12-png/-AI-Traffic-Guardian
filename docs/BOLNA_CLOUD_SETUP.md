# Authorized Bolna demonstration setup

## Current endpoint

The local receiver listens at http://127.0.0.1:8504/bolna.
The temporary tunnel created for this session is:
https://anyway-crossword-knows-females.trycloudflare.com/bolna

Public DNS/HTTPS probing failed from this machine after tunnel creation. Do not treat this URL as verified until it resolves and the authentication test returns 401. The receiver and tunnel processes must stay running. Restarting a quick tunnel gives a new hostname. Copy the new URL into Bolna each time.

Only port 8504 is forwarded. Streamlit must bind to 127.0.0.1:8502, with control-room sign-in. The receiver serves no dashboard, static files, footage or evidence. GET requests return 404. POST /bolna requires X-CCAI-Webhook-Secret. Other POST paths return 404. Unknown execution IDs return 409 before any provider lookup.

## Manual steps in Bolna

1. Open your existing authorized demo agent in Bolna. Keep its currently working voice, phone provider and recipient configuration.
2. Save a copy of its existing prompt. Append the response collection prompt in the next section. Make sure the conversation prompt references {{incident_message}} supplied by CCAI. Test that variables resolve in your agent before dialing.
3. Open Extractions. Create category exactly CCAI Response.
4. Create the four fields listed below, preserving spelling and underscores. Use predefined answers for the first three and numeric free text for ETA. Use the extraction test with a simulated transcript to confirm the resulting raw structure.
5. In the same Extractions tab, locate Webhook Configuration. Enter the currently verified HTTPS URL ending /bolna.
6. Enable Add headers. Name the header X-CCAI-Webhook-Secret. Copy the value of CCAI_WEBHOOK_SECRET privately from the local .env file. This is separate from the control-room password and Bolna API key. Do not put secrets in the URL or prompt.
7. Choose completed and unsuccessful terminal statuses such as no-answer, busy, failed and canceled. Save agent.
8. Bolna Send test uses a sample execution. The receiver deliberately rejects an unregistered sample ID with 409. This checks connectivity only; it is not the completed integration test.
9. For the authorized end-to-end test, analyze a known Serious demo clip once, using your own configured demo number. Respond with the demonstration acknowledgment, availability, explicit dispatch report and ETA. Avoid triggering multiple calls while testing.
10. Open local Emergency Response. Verify the incident ID maps to the returned execution ID, completed is distinct from acknowledged, and dispatch is labeled verbally reported. Verify the supplied ETA appears and no GPS or independently verified dispatch is asserted.
11. Inspect Bolna delivery health. A successful test requires provider delivery success AND the correct local database/timeline update. Until this passes, live integration is pending.

## Prompt to append

You are the CCAI Traffic Guardian demonstration incident reporting assistant.
Read the supplied incident_message and identify the call as an authorized demonstration.
Use only the incident details supplied by CCAI.
Ask these questions one at a time:
- Do you acknowledge this demonstration incident notification?
- For this simulation, is an ambulance available?
- Are you explicitly confirming dispatch for the simulation, or is dispatch still pending?
- What estimated arrival time, in whole minutes, are you reporting?
If availability is negative, record unavailable and do not request a real ambulance.
If the recipient states the ambulance is en route or has arrived, repeat that statement as their report.
If a response is ambiguous, ask once for clarification. Leave missing information unknown.
Never infer acknowledgment from answering, dispatch from acknowledgment, or arrival from an ETA.
Do not invent coordinates, injuries, patient details, availability or times.
Confirm the recipient's reported answers, thank them and end the call.
All dispatch statements in this conversation describe the demonstration.

## Extraction fields

Category name: CCAI Response.

acknowledged: predefined yes, no, unknown.
Prompt: Extract whether the recipient explicitly acknowledged this incident. Answering the phone is insufficient.

ambulance_available: predefined yes, no, unknown.
Prompt: Extract only the recipient's explicit availability statement. Use unknown if absent or ambiguous.

dispatch_status: predefined pending, reported, en_route, arrived, unknown.
Prompt: Use reported only for an explicit affirmative dispatch statement. Use pending when they say dispatch is pending. Use en_route or arrived only when explicitly stated. A request or intention to dispatch is not confirmation. Use unknown when absent.

eta_minutes: numeric free text.
Prompt: Return the recipient's explicitly stated estimated arrival time in whole minutes, from 0 through 1440. Return null when absent. Do not calculate ETA from map distance or infer it from dispatch status.

Expected raw result:
{
  "extracted_data": {
    "CCAI Response": {
      "acknowledged": {"objective": "yes"},
      "ambulance_available": {"objective": "yes"},
      "dispatch_status": {"objective": "reported"},
      "eta_minutes": {"subjective": "12"}
    }
  }
}

The receiver additionally requires the provider's id, agent_id, status and timezone-aware updated_at fields. It retrieves the authoritative record using the server API key. It associates calls by the registered execution-to-incident mapping, never an incoming arbitrary incident ID. Duplicate/stale timestamps cannot update the timeline.

## Start after a restart

In the project directory, terminal 1:
.\.venv\Scripts\python.exe -m src.response_webhook

Terminal 2:
.\tools\bin\cloudflared.exe tunnel --url http://127.0.0.1:8504 --no-autoupdate --logfile output/webhook-tunnel.log

Use the normal dashboard launch in terminal 3 with --server.address 127.0.0.1.
Never point the tunnel at port 8502 or a file-server directory.
The temporary Cloudflare URL has no uptime guarantee. Use a managed named tunnel and stable hostname for repeat demonstrations.

## Security and remaining limits

Webhook header authentication and authenticated provider lookup are both required. The handler never trusts incoming extraction values directly. Secrets remain local and are sent only as credentials over HTTPS.
Replay protection is persistent in SQLite. Dispatch is recipient-reported, not independently verified.
No hospital login is required. Production hospital dispatch APIs and GPS telemetry remain future work.
This is a beta receiver; production still needs edge rate limits, a managed tunnel and individual operator identity.
The local receiver limits simultaneous connections to eight and reconciles the latest 50 registered calls every minute through authenticated provider GET requests. This recovers missed/early webhooks and delayed extraction without placing calls. Set CCAI_FORCE_SIMULATION=1 to disable network reconciliation during testing. High-volume production needs a durable retry queue rather than this bounded beta poller.
A webhook arriving before call registration returns 409; the subsequent reconciliation can recover the registered execution.
GitHub publishing remains paused.

Official references:
https://www.bolna.ai/docs/post-call/polling-call-status-webhooks
https://www.bolna.ai/docs/prompting/using-extractions
https://www.bolna.ai/docs/api-reference/executions/get_execution
https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
## Historical connectivity test (not a current availability guarantee)

The temporary URL https://anyway-crossword-knows-females.trycloudflare.com/bolna resolved during the previous test. Unauthenticated POST returned 401. Requests to /.env, /output/alerts.json and /_stcore/health returned 404. Quick-tunnel addresses expire: verify the running tunnel before configuring a new demonstration.

An authenticated public delivery for a previous authorized call returned 200. A second identical delivery also returned 200 with only one stored busy event. The receiver verified the real result through the Bolna execution API. No new phone call was placed.

The first authenticated attempt returned 503 because the receiver process lacked working outbound provider access in its restricted execution context. Restarting that receiver with outbound network permission resolved the issue. Firewall and authentication protections were retained.

A separate simulated completed/acknowledged/dispatch-reported result was stored in a temporary database and verified in the real response-tracker Streamlit component with the correct incident and reported ETA. This proves local rendering, not that the hosted agent's extraction configuration is complete. Hosted verbal dispatch end-to-end verification remains pending.
