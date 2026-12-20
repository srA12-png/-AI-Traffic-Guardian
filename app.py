"""Streamlit dashboard for the recorded-camera Ledathon demo."""

import json

import logging

import os

import re

import time

import subprocess

from datetime import datetime

from pathlib import Path

from uuid import uuid4

from zoneinfo import ZoneInfo



# Keep fatal decoder errors visible while avoiding repeated recoverable FFmpeg messages.
# Override OPENCV_FFMPEG_LOGLEVEL=16 when diagnosing a damaged video.
import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

import cv2

import streamlit as st

import yaml

from dotenv import dotenv_values



from src.ambulance_caller import resolve_location

from src.demo_receiver import demo_receiver

from src.dispatch_route import DISPATCH_SECONDS, TRAVEL_SECONDS

from src.dispatch_view import live_dispatch, show_dispatch

from src.incident_presentation import playback_copy, incident_pdf

from src.utils import ALERT_DETECTOR_REVISION



st.set_page_config(page_title="CCAI Traffic Guardian", layout="wide")

st.html(Path(__file__).resolve().parent / "assets/traffic_guardian.css")
from src.control_room_access import require_control_room
require_control_room()




config = yaml.safe_load(Path("config/config.yaml").read_text())

camera = config["emergency"]["location"]

bolna = {key: value for key, value in os.environ.items() if key.startswith("BOLNA_")}

bolna.update({key: value for key, value in dotenv_values(".env").items() if key.startswith("BOLNA_") and value is not None})

# Keep live demonstrations available through an explicit launch setting.

if os.environ.get("CCAI_FORCE_SIMULATION") == "1" or os.environ.get("CCAI_ENABLE_LIVE_DEMO") != "1":

    bolna["BOLNA_SIMULATION_MODE"] = "true"

live = bolna.get("BOLNA_SIMULATION_MODE", "true").lower() == "false"

checkpoint = os.environ.get("CCAI_ROLLOVER_CHECKPOINT", "D:/CCAI_Training/runs/cctv_research_batch4/weights/best.pt")

vehicle_checkpoint = Path(config.get("detection", {}).get("model_path", "yolo11s.pt"))



@st.cache_data(ttl=30, show_spinner=False)

def inference_device():

    import torch

    if config.get("detection", {}).get("device") == "cpu" or not torch.cuda.is_available():

        return "CPU"

    return torch.cuda.get_device_name(0)



available = vehicle_checkpoint.is_file() and Path(checkpoint).is_file()

with st.container(key="command_header"):

    brand, status = st.columns([3, 2])

    brand.title("CCAI Traffic Guardian")

    brand.caption("Intelligent Accident Detection & Response · Developed by En Setu")

    status.write(f"**{'Models available' if available else 'Model files unavailable'}** · {inference_device()}")

    status.caption(datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y · %H:%M:%S IST"))

    status.caption("Demonstration · Live authorized recipient" if live else "Demonstration · Simulated notifications")

    page = st.radio("Navigation", ("Command Center", "Video Analysis", "Emergency Response",

                    "Incident History", "Evidence Gallery", "System Information"), key="view",

                    horizontal=True, label_visibility="collapsed")






def select_analysis():

    st.session_state.view = "Video Analysis"



with st.sidebar:

    st.subheader("En Setu")

    st.divider()

    uploaded = st.file_uploader("Traffic camera clip", type=["mp4", "mov", "avi", "mkv"],

                                max_upload_size=100, on_change=select_analysis)

    retry = st.button("Analyze again", disabled=uploaded is None, on_click=select_analysis)

    with st.expander("Camera settings"):

        label = st.text_input("Camera name or road", value=camera.get("label") or "")

        lat = st.text_input("Camera latitude", value=str(camera["latitude"]) if camera.get("latitude") is not None else "")

        lon = st.text_input("Camera longitude", value=str(camera["longitude"]) if camera.get("longitude") is not None else "")

    phone = bolna.get("BOLNA_DEMO_RECIPIENT_PHONE", "").strip()



# Selecting another upload must immediately clear the old report, even before

# Analyze is clicked or if processing the new file fails.

upload_identity = getattr(uploaded, "file_id", None) if uploaded is not None else None

if st.session_state.get("upload_identity") != upload_identity:

    for key in list(st.session_state):

        if key.startswith("demo_") or key.startswith("dispatch_start_"):

            del st.session_state[key]

    st.session_state.upload_identity = upload_identity





from src.dashboard_ui import (archive_index, show_command, show_history,

                              show_response_timeline, show_video_metrics, show_gallery)



def show_alert(alert, receipts, *, show_photo=True):
    if alert.get('analysis_status') == 'incomplete':
        st.warning('This incident was saved during an incomplete analysis. Remaining footage was not verified.')

    location = alert["details"].get("location") or {}

    color = {"SERIOUS": "red", "MODERATE": "orange"}.get(alert["severity"], "green")

    st.badge(alert["severity"].title(), color=color)

    st.subheader(f"{alert['details'].get('accident_type', 'Incident').replace('_', ' ').title()} · {alert['timestamp_sec']:.2f} s")

    st.caption(f"Incident {alert.get('incident_id', 'Unavailable')}")

    participants = sorted({p["class_name"] for p in alert["details"].get("participants", []) if p.get("class_name")})

    st.write("Participant types", ", ".join(participants) or "Unavailable")

    st.caption(f"Frame {alert['frame_idx']}")

    if alert['details'].get('timestamp_kind') == 'visual_confirmation':

        st.caption("This timestamp shows the confirmed visual pose; the exact impact time is unknown.")

    st.write(alert["details"].get("description", "Detected event"))

    details = alert["details"]

    if "vehicles_involved" in details:

        prefix = "At least " if details.get("vehicle_count_status") == "minimum_observed" else ""

        st.write(f"Involved vehicles: {prefix}{details['vehicles_involved']}")

    if details.get("vehicle_count_limitation"):

        st.caption(details["vehicle_count_limitation"])

    st.caption("Severity is estimated from visible motion; medical injuries are unknown.")

    if details.get("crowd"):

        crowd = details["crowd"]

        st.write(f"Visible people: {crowd['person_count']} · Near incident: {crowd['persons_in_zone']}")

        if crowd.get("gathering"):

            st.caption("People gathered near the confirmed incident during the observed interval.")

    else:

        st.caption("People near incident: unavailable")

    if "vehicles_involved" not in details:

        st.caption("Involved vehicle count unavailable")

    st.caption("Nearby traffic and bystanders are separate from the recorded participant count.")

    left, right = st.columns(2) if show_photo else (None, st)

    if show_photo and alert.get("evidence") and Path(alert["evidence"]).is_file():

        left.image(alert["evidence"], caption=alert["details"].get("description", "Incident evidence"))

    if location.get("status") == "identified":

        right.write(location.get("label") or "Configured camera")

        right.write(f"{location['latitude']}, {location['longitude']}")

    else:

        right.info("Camera coordinates unavailable")

    st.download_button("Download demonstration report (PDF)", incident_pdf(alert),

                       file_name=f"CCAI-{alert.get('incident_id', 'incident')}.pdf", mime="application/pdf")

    receipt = receipts.get(alert.get("incident_id"))

    if receipt:

        st.success(f"Demo receiver accepted the alert at {receipt['received_at']}")

        with st.expander("Received incident payload"):

            st.json(receipt)

    elif "emergency_response" in alert:

        st.write("Alert delivery", alert["emergency_response"]["status"])

    call = alert.get("bolna_demo_call", {})

    if call:

        from src.dashboard_ui import status_of
        st.write("Bolna call", status_of(alert))

        if message := call.get("user_data", {}).get("incident_message"):

            with st.expander("Prepared call message"):

                st.write(message)

        if call.get("execution_id"):

            st.code(call["execution_id"])

if uploaded is not None and (retry or not st.session_state.get("demo_attempted")):

    st.session_state.demo_attempted = True

    for key in ("demo_run", "demo_video", "demo_video_name", "demo_failed"):

        st.session_state.pop(key, None)

    try:

        location = resolve_location({"latitude": lat.strip() or None, "longitude": lon.strip() or None,

                                     "label": label.strip(), "source": "fixed_camera"})

        if location["status"] != "identified":

            raise ValueError("Enter both camera coordinates before starting the demo.")

        if live and (not bolna.get("BOLNA_API_KEY") or not bolna.get("BOLNA_AGENT_ID") or not re.fullmatch(r"\+[1-9]\d{7,14}", phone)):

            raise ValueError("Set your Bolna API key, agent ID and personal number with country code in .env, then refresh.")

        from src.pipeline import AccidentDetectionPipeline



        from src.runtime_config import configure_detection
        configure_detection(config, live=live)

        run = Path("output/demo_runs") / uuid4().hex

        run.mkdir(parents=True)

        suffix = Path(uploaded.name).suffix.lower()

        if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:

            raise ValueError("Upload an MP4, MOV, AVI, or MKV video.")

        if not 0 < uploaded.size <= 100 * 1024 * 1024:

            raise ValueError("Upload a video between 1 byte and 100 MB.")

        safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(uploaded.name).stem)[:80]

        video = run / f"upload_{safe_stem}{suffix}"

        video.write_bytes(uploaded.getbuffer())

        config.setdefault("video", {}).update(archive_dir=str(run / "evidence"), save_annotated=True,

                                              diagnostics=os.getenv("CCAI_MOTION_DIAGNOSTICS") == "1")

        st.session_state.demo_run = str(run)

        st.session_state.demo_video = str(video)

        st.session_state.demo_video_name = uploaded.name

        with st.status("Analyzing camera footage…", expanded=True) as progress, demo_receiver() as (endpoint, receipts):

            config["emergency"].update(location=location, webhook_url=endpoint, bolna=bolna)

            def show_evidence_before_call(alert):
                from src.attention_alert import notify_incident
                notify_incident(alert)


                progress.write(f"Evidence saved · frame {alert['frame_idx']} · {alert['severity'].title()}")



            def report(alert):


                if alert["incident_id"] in receipts:

                    (run / "receipts.json").write_text(json.dumps(receipts, indent=2))

                    st.write(f"Frame {alert['frame_idx']} · demo receiver acknowledged the alert.")

            progress.write("Opening the video and preparing the detection models.")

            pipeline = st.session_state.get("analysis_pipeline")

            if pipeline is None or pipeline.config.get("collision") != config["collision"]:

                pipeline = AccidentDetectionPipeline(config)

                st.session_state.analysis_pipeline = pipeline

            else:

                pipeline.config = config

            progress.write("Analyzing frames and tracking vehicles. Confirmed evidence will appear here as it is saved.")

            frame_progress = st.progress(0, text="Starting frame analysis")
            def update_progress(done, total):
                text = f"Analyzed {done:,} of {total:,} frames" if total else f"Analyzed {done:,} frames"
                frame_progress.progress(min(done / total, 1.0) if total else 0, text=text)
            alerts = pipeline.process_video(

                str(video), str(run), on_evidence=show_evidence_before_call, on_alert=report, on_progress=update_progress,

            )

            st.session_state.demo_run = str(run)

            st.session_state.demo_video = str(video)

            st.session_state.demo_video_name = uploaded.name


            progress.update(label=f"Analysis complete · {len(alerts)} detected events", state="complete")

    except ValueError as exc:

        st.session_state.demo_failed = True

        st.error(str(exc))

    except (OSError, RuntimeError, cv2.error):

        st.session_state.demo_failed = True

        logging.getLogger(__name__).exception("Video analysis failed")

        st.error("Analysis could not finish. Check the video format and available disk space.")



run = Path(st.session_state.get("demo_run", "output/no_selected_analysis"))

records_file = run / "alerts.json"

saved_alerts = json.loads(records_file.read_text(encoding="utf-8")) if records_file.exists() else []

alerts = [alert for alert in saved_alerts if alert.get("detector_revision") == ALERT_DETECTOR_REVISION]

archived_run = bool(saved_alerts) and not alerts

receipt_file = run / "receipts.json"

receipts = json.loads(receipt_file.read_text()) if receipt_file.exists() else {}

if page == "Emergency Response":

    st.header("Emergency Response")
    from src.response_ui import response_tracker
    response_tracker()


    show_response_timeline(alerts)

    st.subheader("Ambulance simulation")

    routes = [

        receipt for alert in alerts

        if alert.get("severity") == "SERIOUS"

        and (receipt := receipts.get(alert.get("incident_id")))

        and receipt.get("incident", {}).get("severity") == "SERIOUS"

        and receipt.get("location", {}).get("status") == "identified"

    ]

    if routes:

        chosen = st.selectbox("Simulation incident", range(len(routes)),

                              format_func=lambda i: routes[i]["incident_id"])

        receipt = routes[chosen]

        started = st.session_state.get(f"dispatch_start_{receipt['incident_id']}", time.monotonic())

        if time.monotonic() - started < DISPATCH_SECONDS + TRAVEL_SECONDS:

            live_dispatch(receipt)

        else:

            show_dispatch(receipt)

    else:

        st.info("There is no ambulance route for the current analysis. A confirmed serious incident needs camera coordinates and a demo receiver acknowledgment.")

    st.subheader("Call history")

    history = []

    records = Path("output")

    from src.dashboard_ui import archive_index, status_of
    for folder, summary, incidents in archive_index(records):

        for incident in incidents:

            call = incident.get("bolna_demo_call")

            if not call or call.get("status") == "demo_call_limit":

                continue

            details = incident.get("details", {})

            location = details.get("location", {})

            data = call.get("user_data", {})

            timestamp = call.get("accepted_at") or call.get("requested_at") or data.get("timestamp")

            camera = data.get("camera") or location.get("label") or data.get("location")

            history.append((timestamp or "", {

                "Call time (IST)": datetime.fromisoformat(timestamp).astimezone(

                    ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M:%S") if timestamp else "Unavailable",

                "Status": status_of(incident),

                "Camera / accident area": camera,

                "Latitude": data.get("latitude", location.get("latitude")),

                "Longitude": data.get("longitude", location.get("longitude")),

                "Severity": incident.get("severity"),

                "Vehicles": data.get("vehicles_involved", details.get("vehicles_involved")),

                "Video time (s)": incident.get("timestamp_sec"),

                "Incident ID": incident.get("incident_id"),

                "Bolna execution ID": call.get("execution_id"),

            }))

    if history:

        st.dataframe([record for _, record in sorted(history, key=lambda row: row[0], reverse=True)],

                     hide_index=True, width="stretch")

    else:

        st.info("Call records will appear here after an incident triggers a call.")

if page == "Video Analysis":

    st.header("Video Analysis")

    show_video_metrics(run)

    if "demo_video" in st.session_state and not archived_run:

        if name := st.session_state.get("demo_video_name"):

            st.text(f"Analyzed video: {name}")

        original_path = Path(st.session_state.demo_video)

        annotated = run / f"{original_path.stem}_annotated.mp4"

        with st.container(key="comparison"):

            original, evidence_column = st.columns(2)

            original.subheader("Original footage")

            if original_path.is_file() and not st.session_state.get("demo_failed"):

                try:

                    with st.spinner("Preparing playback…"):

                        original.video(str(playback_copy(original_path, "original")), alt="Original footage")

                except (OSError, RuntimeError, subprocess.SubprocessError):

                    original.info("Browser preview unavailable for this recording.")

            else:

                original.info("Video unavailable.")

            evidence_column.subheader("Incident evidence")

            evidence_slot = evidence_column.empty()

            if not alerts:

                evidence_slot.info("No incident evidence is available for this upload.")

            if annotated.is_file() and not st.session_state.get("demo_failed"):

                with annotated.open("rb") as data:

                    original.download_button("Download annotated video", data, file_name=annotated.name, mime="video/mp4")

    if archived_run:

        st.info("This run was generated by an older detector. Analyze the clip again for current results.")

    elif "demo_run" not in st.session_state and alerts:

        st.caption("Saved incident records from the last CLI run")

    if alerts:

        st.subheader("Accident timeline")

        st.caption("Select a recorded event to inspect its evidence frame. Normal-traffic and aftermath intervals are unavailable unless explicitly recorded.")

        choices = sorted(range(len(alerts)), key=lambda i: alerts[i]["timestamp_sec"])

        selection = st.selectbox("Incident", choices, format_func=lambda i: f"{alerts[i]['timestamp_sec']:.2f} s · {alerts[i]['details'].get('accident_type', 'Incident').replace('_', ' ')} · frame {alerts[i]['frame_idx']}")

        incident = alerts[selection]

        beside_video = "demo_video" in st.session_state and not archived_run

        if beside_video:

            photo = Path(incident.get("evidence") or "")

            if photo.is_file():

                evidence_slot.image(str(photo), caption=f"{incident['timestamp_sec']:.2f} s · {incident['details'].get('description') or incident['severity']}", width="stretch")

            else:

                evidence_slot.info("The saved evidence image for this incident is unavailable.")

        show_alert(incident, receipts, show_photo=not beside_video)

    elif st.session_state.get("demo_failed"):

        st.info("This analysis did not finish. Any saved evidence above is incomplete.")

    elif "demo_run" in st.session_state and records_file.exists() and not archived_run:

        st.info("No incident was confirmed. The available video evidence may be insufficient to determine what happened.")

    elif not archived_run:

        st.info("Upload a clip and enter its camera coordinates to begin.")

if page in {"Command Center", "Incident History", "Evidence Gallery"}:

    sessions = archive_index(Path("output"))

    if page == "Command Center":

        show_command(sessions)

    elif page == "Incident History":

        show_history(sessions, show_alert)

    else:

        show_gallery(sessions, run)



if page == "System Information":

    st.header("System Information")

    st.write("Inference device", inference_device())

    pipeline = st.session_state.get("analysis_pipeline")

    for name, model, path in (

        ("Vehicle YOLO", getattr(getattr(pipeline, "detector", None), "model", None), vehicle_checkpoint),

        ("Accident-region YOLO", getattr(pipeline, "region_model", None), Path(checkpoint)),

    ):

        st.write(name, f"{path} · {'loaded in session' if model is not None else 'configured'}")

        results = getattr(getattr(model, "predictor", None), "results", None)

        speed = results[0].speed.get("inference") if results else None

        st.caption(f"Latest measured inference: {speed:.1f} ms/image" if speed is not None else "Measured inference speed unavailable")

    st.write("Standalone scene CNN", "Inactive in the dashboard pipeline")

    from src.dashboard_ui import read_json

    report_path = Path(checkpoint).parent.parent / "held_out_metrics.json"

    metrics = read_json(report_path, {})

    if metrics.get("checkpoint") and Path(metrics["checkpoint"]).resolve() == Path(checkpoint).resolve():

        st.subheader("Accident-region detector · held-out images")

        for column, name in zip(st.columns(3), ("precision", "recall", "f1")):

            value = metrics.get(name)

            column.metric(name.upper() if name == "f1" else name.title(), f"{value:.1%}" if isinstance(value, (float, int)) else "Unavailable")

        st.caption(f"Source: {report_path.name}. End-to-end video accuracy unavailable here.")

    else:

        st.caption("Checkpoint evaluation metrics unavailable.")

    show_video_metrics(run)

    st.write("Notification mode", "Live demo" if live else "Simulation")

    if not available:

        st.warning("One or more model files are unavailable.")

    st.caption("Analysis uses uploaded recordings. Performance measurements are taken from completed runs.")

