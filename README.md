# CCAI Traffic Guardian — Team En Setu

A Streamlit accident-to-ambulance research demonstration: uploaded CCTV footage → supported accident detection → configured camera location → evidence and emergency notification.

## What is included

- Vehicle detection and tracking with temporal incident analysis.
- An additional locally trained accident-region YOLO checkpoint used by supported recovery paths.
- Incident reports, annotated exports, searchable evidence, PDF reports and attention alerts.
- Authorized Bolna demonstration calls for serious incidents, duplicate protection and response tracking.
- A clearly labeled ambulance route simulation. Verbal dispatch reports are not independently verified dispatch.

Models, videos, CCTV reference images, evidence, databases and credentials are deliberately **not included**. This repository starts with clean history; it does not import the old repository's evidence-containing commits.

## Local setup

1. Clone this repository and install `requirements.txt` into a Python virtual environment. `requirements-tested-windows.txt` records the tested Windows Python 3.13 environment; CUDA packages may need their original PyTorch package index.
2. Copy `.env.example` to `.env`. Configure the control-room password digest (`CCAI_CONTROL_ROOM_SHA256`); see [response tracker setup](docs/EMERGENCY_RESPONSE_TRACKER.md). Keep real secrets local.
3. Supply the vehicle checkpoint configured in `config/config.yaml` (`yolo11s.pt`). Supply your authorized accident-specific checkpoint and set `CCAI_ROLLOVER_CHECKPOINT` to its absolute path. The original development default is `D:/CCAI_Training/runs/cctv_research_batch4/weights/best.pt` and is not portable.
4. Start the dashboard with calls simulated:

```powershell
$env:CCAI_FORCE_SIMULATION = "1"
$env:CCAI_ENABLE_LIVE_DEMO = "0"
$env:CCAI_ROLLOVER_CHECKPOINT = "D:\path\to\accident-model\best.pt"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open http://127.0.0.1:8502, sign in and upload a video. Analysis starts automatically. Each new upload has independent processing state. The configured Visakhapatnam camera coordinates are demonstration coordinates, not a location inferred from video pixels.

For command-line analysis using the same detection configuration:

```powershell
python main.py --video "D:\path\to\video.mp4"
```

Default CLI results are saved under `output/demo_runs` and can appear in dashboard history.

## Authorized live demonstration calls

Set your Bolna credentials and personal demonstration recipient in local `.env`, with `BOLNA_SIMULATION_MODE=false`. Restart the dashboard with `CCAI_FORCE_SIMULATION=0` and `CCAI_ENABLE_LIVE_DEMO=1` only when live calls are intended. Serious incidents trigger calls; non-serious incidents do not. A provider-accepted request does not guarantee the recipient answered.

[Cloud webhook setup](docs/BOLNA_CLOUD_SETUP.md) explains the authenticated receiver. Never expose the dashboard, footage, databases or evidence through the webhook tunnel. Hosted-agent configuration and public tunnel availability require separate end-to-end verification.

## Validation and limitations

```powershell
$env:CCAI_FORCE_SIMULATION = "1"
$env:CCAI_ENABLE_LIVE_DEMO = "0"
python -m unittest discover -s tests -v
```

The December 2026 review ran 60 automated checks: 59 passed and one optional recorded-video test was skipped. Separate actual-model Streamlit upload validation detected incidents in all six development accident clips, produced no incidents in the parked-bike and approach-control clips, and produced only one incident for the replayed rollover in video111. All validation calls were simulated. See [review results](docs/REVIEW_FIX_RESULTS.md) for timings, implementation changes and limitations.

These are development regressions, not an unseen-video accuracy benchmark. Detection uses model outputs and uncalibrated temporal rules; injuries, physical impact energy and obstacle identity are not reliably inferred. Severity is estimated. Crowds are context, not independent accident proof. Fire/smoke detection and unreliable image/temporal CNN models are inactive. Experimental independent-region detection is not enabled for production live calls.

GPU inference was exercised in the separate CUDA environment on the development RTX 3050 laptop. Verify `torch.cuda.is_available()` in your own environment. Full-video processing can take several minutes. The login and webhook controls are intended for a private beta demonstration, not production emergency-service deployment.

Older experiment notes in `UPGRADE_RESULTS.md` are historical; use the dated review results for the latest recorded regression run.
