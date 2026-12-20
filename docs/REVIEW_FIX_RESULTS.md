# CCAI review fixes and validation — 20 December 2026

## Implemented changes

- Shared dashboard/CLI detection configuration, preserving the existing checkpoint,
  recovery paths and thresholds. Experimental independent region candidates remain
  disabled in production; this work does not claim a validated new detector.
- Default CLI outputs now use `output/demo_runs`. History also discovers legacy
  `output/<run-id>` results.
- Short decoding reads against a known frame count are reported as incomplete,
  not successful. Saved incidents are retained and marked incomplete. A container
  with inaccurate frame-count metadata may need re-exporting; unknown frame counts
  cannot provide this completeness check.
- Removed filename-based Moderate filtering. Explicit historical reviewed labels
  remain presentation metadata; new incident reports take precedence.
- Corrected notification totals and joined provider call status into incident
  views, history and PDF reports. Dispatch remains recipient-reported, not verified.
- Same-timestamp extraction enrichment is accepted without duplicate timeline
  events or erasing known fields. Conflicting equal-time updates are rejected.
- The receiver limits concurrent connections to eight and polls the latest 50
  registered executions once per minute to recover missed webhooks. This performs
  authenticated GET requests only, never a new call. Simulation disables polling.
- Login attempts are limited across sessions in the server process (five/minute).
  Sessions expire after 30 minutes of inactivity or eight hours total; sign-out
  is provided. This is still a shared-password demo, not enterprise identity/RBAC.
- Streamlit defaults to localhost with CORS/XSRF protections enabled.
- Archive JSON reads are cached with file modification-time invalidation.
  Exact source frames are reused when the temporal buffer fits 128 MiB; larger
  videos retain the previous reread behavior to protect laptop memory.
- Improved keyboard focus outlines, caption contrast, narrow-screen gallery
  layout, reduced-motion support, chart table alternatives and gallery page focus.
- Recorded installed package versions in `requirements-tested-windows.txt`.
  No dependency installation, model training or credential replacement occurred.

## Automated checks

60 tests executed: **59 passed, one optional recorded-video test skipped**.
The separate real-upload test below exercises recorded videos with the actual
models. Unit/integration coverage includes duplicate notifications, upload state
isolation, evidence-before-call ordering, gallery pagination, sound deduplication,
login expiry/attempt limits, short decoding reads, authenticated local webhooks,
invalid agent responses, delayed extraction and missed-webhook reconciliation.

Test log: `output/review_fix_tests.log`.

## Actual Streamlit upload validation

Used Streamlit AppTest with the actual GPU models, processing, evidence, reports
and navigation code. Only control-room authentication was bypassed inside this
isolated test process. External call requests were blocked; the local demo
receiver was allowed. Each upload was followed by a rerun to check duplicate
processing. Production evidence and call records were not used as test output.

| Video | Incidents | Result | Video timestamp | Involved vehicles | Call | Upload processing wall time |
|---|---:|---|---:|---:|---|---:|
| video101 | 1 | Serious rollover | 4.48 s | 1 | Simulated | 168.88 s |
| video102 | 1 | Serious; model/rule type: head-on collision | 3.83 s | 2 | Simulated | 31.01 s |
| video104 | 1 | Serious rollover | 5.83 s | 1 | Simulated | 30.16 s |
| video111 | 1 | Serious rollover, no replay duplicate | 7.44 s | 1 | Simulated | 112.39 s |
| video124 | 1 | Serious collision, subtype unspecified | 3.32 s | 2 | Simulated | 14.75 s |
| video147 | 1 | Moderate collision, subtype unspecified | 3.37 s | 2 | None, preserving serious-only calls | 142.38 s |
| parked-bikes | 0 | No confirmed incident | — | — | None | 20.46 s |
| approach-control | 0 | No confirmed incident | — | — | None | 9.60 s |

All eight uploads completed without UI errors. Evidence files existed for every
reported incident. Reruns created no additional analyses. All six navigation pages
rendered. Saved video101/video111 evidence was visually inspected and highlights
the overturned cars. Counts and type labels in this table are actual pipeline
outputs, not independently established accuracy metrics.

Results: `output/review_validation/20261220-132010/results.json`.
Log: `output/review_dashboard_validation_final.log`.

Browser verification confirmed the private sign-in page is reachable and the
keyboard skip link and password-field focus work. Automated component tests cover
gallery navigation and sound creation; actual audible playback, full mobile
interaction and screen-reader/WCAG compliance are not certified by these tests.

## Remaining limitations and deployment state

- These are development regression clips, not a genuinely unseen evaluation set.
  No generalization, precision, recall or F1 improvement is claimed.
- Full-video processing remains substantial on longer/high-resolution clips.
  Network notification requests retain their existing bounded synchronous waits.
- The previously exposed Bolna API key needs owner-controlled rotation in Bolna
  and replacement in the local `.env`. It was not revoked automatically because
  that would interrupt the working calling agent.
- Hosted-agent extraction, public tunnel availability and live verbal-dispatch
  end-to-end integration still need a separately authorized live verification.
- Production requires individual operator identity, edge rate limiting and a
  durable high-volume reconciliation queue. The local polling limit is 50 calls.
- The user requested live calling be restored after testing. The dashboard was
  restarted at `http://127.0.0.1:8502/` with live calling explicitly enabled and
  its health endpoint returned `ok`. Tests remained simulated and isolated.
- GitHub publishing remains paused.
