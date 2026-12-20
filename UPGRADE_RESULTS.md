# Accident recognition upgrade — implementation and validation

## Implementation

Preserved the Streamlit upload/dashboard, camera location, archive, annotated export, receiver, dispatch presentation and Bolna integration. No live calls were placed during upgrade testing.

Changes are in `app.py`, `main.py`, `config/config.yaml`, `models/download_models.py`, `src/pipeline.py`, `src/detector.py`, `src/tracker.py`, `src/collision_detector.py`, `src/severity_classifier.py`, `src/crowd_analyzer.py`, `src/utils.py` and `src/__init__.py`. New modules: `src/motion_evidence.py`, `src/track_identity.py`, `src/incident_registry.py`. Updated/added tests: `tests/test_collision_detector.py`, `tests/test_demo_pipeline.py`, `tests/test_dashboard.py`, `tests/test_recorded_clips.py`, `tests/test_temporal_support.py`. Reproducible footage evaluation: `tools/evaluate_accidents.py`.

The active pipeline no longer uses the old camera-template recognizers or fire/smoke inference. It uses FPS/size-normalized trajectories, camera-compensated optical flow, short-gap visual tracking, local rotation, post-contact evidence, participant-only reporting and per-incident deduplication. Crowd information cannot establish an accident or promote severity. A new upload clears stale reports immediately; new analyses reset temporal state. Evidence and report persistence precede notification. Scores are severity indices, not calibrated confidence.

## Automated checks

`python -m unittest discover -s tests -v`: **39 passed, 1 opt-in footage test skipped** (40 discovered). Recorded footage is evaluated separately below. These include synthetic collisions at multiple frame rates and resolutions, rear-end and head-on response, continued motion after impact, partial track loss, normal braking, parked bikes, shape jitter, camera movement, brightness changes, crowd context, multi-vehicle merging, two consecutive analyses, evidence-before-call ordering, receiver delivery, annotated export and mocked/simulated Bolna calls. Compilation checks passed. The local dashboard health endpoint returned `ok`.

These synthetic and integration checks verify implementation behavior; they do not establish real-world accident accuracy.

## Remaining limitations

This is **not a completed general-purpose accurate accident recognizer**. Truck rollovers, bike impacts, existing overturned scenes without a visible transition and heavy occlusion remain limitations. No verified accident-specific weights were installed. The reviewed model cards and suitability assessment are linked in README.md. There is no sufficiently labeled unseen dataset here to claim generalization. No independently labeled localization boxes are available, so localization accuracy is unmeasured. Motorcycle falls, real multi-vehicle pileups and pedestrian impacts lack sufficient real-video validation.

The installed PyTorch is CPU-only despite the laptop having an RTX 3050. CUDA selection and FP16 support remain in code, but GPU execution was not tested or enabled. Official CUDA package availability was checked; the running environment was not replaced. CPU processing is slower than playback. No physical speed, medical injury or exact unseen impact timestamp is inferred.

## Run

```powershell
Set-Location 'C:\Users\SIVA REDDY\ccai-app'
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python tools/evaluate_accidents.py --video-dir 'C:\Users\SIVA REDDY\Desktop\CCAI Videos'
```

## Accuracy comparison method

Five crash recordings and one parked-bike control are compared against the pre-upgrade code snapshot. Event matching uses manually reviewed time intervals; saved final evidence is also inspected for the incident region and participants. The rollover timestamp denotes visible confirmation, not a claim about the first physical impact. The edited truck recording contains replays of the same incident, counted once.

The old baseline detected four of the five crash recordings, including two camera-specific template-assisted detections. The bus/motorcycle incident was missed. It produced no additional alerts in these six clips. This narrow development result does not validate either detector on unseen cameras. Removing template-specific recognition means the previous truck demonstration can regress; this must not be presented as an across-the-board accuracy improvement.

Two extra negative controls are extracted from pre-impact normal traffic and post-impact crowd/passing footage. Both produced zero new incident alerts. The latter result is only a no-new-impact test: recognition of an already overturned scene remains unsupported.

## Final recorded-video results

| Clip | Final result | Processing time (CPU) |
|---|---|---|
| video101.mp4 | 4.48s SERIOUS, 1 vehicle(s) | 248.0s |
| video102.mp4 | 3.83s SERIOUS, 2 vehicle(s) | 61.1s |
| video104.mp4 | Missed accident | 55.2s |
| video124.mp4 | Missed accident | 17.2s |
| video147.mp4 | 3.37s MODERATE, 2 vehicle(s) | 183.5s |
| parked-bikes.mp4 | No alerts (correct negative) | 18.7s |

Event-level results on five labeled crash recordings plus the parked-bike control: TP=3, FP=0, FN=2; precision=1.00, recall=0.60, F1=0.75. No duplicate alerts. These figures are from a small reused development set, not deployment accuracy.

Vehicle counts matched the reviewed labels in 3/3 matched events. Missed events do not count as correctly counted vehicles. Rollover was explicitly recognized in 1/3 recordings containing rollover (including the side-impact aftermath in video147).

The old template-assisted baseline detected 4/5 crash events (precision 1.00, recall 0.80, F1 0.89). The final general pipeline detects 3/5 (precision 1.00, recall 0.60, F1 0.75). This is a recall regression, primarily from removing the truck-specific template matcher. The side-impact event in video147 remains MODERATE and does not produce a call; its later rollover/severity is missed. **The full requested accuracy upgrade is therefore incomplete.**

Raw final results: `output/upgrade_validation/final/results.json`. Baseline: `output/upgrade_validation/baseline_results.json`. Extra controls: `output/upgrade_validation/controls/results.json`. Unit results: `output/upgrade_validation/unit_final.log`. Evidence photos are beside each final video result.
