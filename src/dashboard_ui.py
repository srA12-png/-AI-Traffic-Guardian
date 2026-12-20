"""Presentation helpers for saved Traffic Guardian results."""
from collections import Counter
import json
from pathlib import Path
import re
from functools import lru_cache
from copy import deepcopy

# Keep fatal decoder errors visible while avoiding repeated recoverable FFmpeg messages.
# Override OPENCV_FFMPEG_LOGLEVEL=16 when diagnosing a damaged video.
import os
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "8")

import cv2
import streamlit as st


@lru_cache(maxsize=512)
def _read_json_version(path, modified, size):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_json(path, fallback):
    try:
        info = path.stat()
        return deepcopy(_read_json_version(str(path.resolve()), info.st_mtime_ns, info.st_size))
    except (OSError, ValueError):
        return fallback


def archive_index(root):
    folders = [root, *sorted({p.parent for pattern in ('*/analysis.json', 'demo_runs/*/analysis.json',
                                                       '*/alerts.json', 'demo_runs/*/alerts.json')
                             for p in root.glob(pattern)}, reverse=True)]
    return [(folder, read_json(folder / "analysis.json", {}),
             read_json(folder / "alerts.json", [])) for folder in folders]


def status_of(alert):
    call = alert.get("bolna_demo_call") or {}
    status = call.get("status")
    if call.get('execution_id'):
        from src.response_tracker import latest_call_status
        status = latest_call_status(call['execution_id']) or status
    if not status:
        return "No notification recorded"
    return {"initiated": "Initiated · provider accepted request",
            "simulated": "Simulated · demonstration only",
            "completed": "Completed · recorded by provider",
            "failed": "Failed",
            "delivery_unknown": "Delivery unknown"}.get(status, status.replace("_", " ").title())


def source_name(folder, summary):
    return summary.get("source_name") or next((p.name for p in folder.glob("upload_*.*")
          if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"} and not p.stem.endswith("_annotated")), folder.name)


def show_command(sessions):
    st.header("Command Center")
    records = [a for _, _, alerts in sessions for a in alerts]
    measured = [(folder, summary) for folder, summary, _ in sessions
                if summary.get("frames") and summary.get('status') != 'incomplete']
    values = {
        "Videos analyzed": len(measured),
        "Accidents detected": len(records),
        "Serious incidents": sum(a.get("severity") == "SERIOUS" for a in records),
        "Vehicles involved": sum((a.get("details", {}).get("vehicles_involved") or 0) for a in records),
        "Crowds detected": sum(bool((a.get("details", {}).get("crowd") or {}).get("gathering")) for a in records),
        "Notifications processed": sum((a.get('bolna_demo_call') or {}).get('status') in
                                       {'initiated', 'simulated', 'completed', 'failed', 'delivery_unknown'}
                                       for a in records),
    }
    for start in (0, 3):
        for col, (name, amount) in zip(st.columns(3), list(values.items())[start:start+3]):
            col.metric(name, amount)
    st.caption("Totals use saved analysis runs and incident reports. Reanalyzing a video creates a new run.")
    incomplete = sum(summary.get('status') == 'incomplete' for _, summary, _ in sessions)
    if incomplete:
        st.warning(f'{incomplete} saved analysis run(s) ended before the reported video end. '
                   'Their saved incidents remain available; the remaining footage was not verified.')
    if not records and not measured:
        st.info("Upload a traffic camera clip to begin.")
        return
    charts = [
        ("Incidents by severity", Counter(a.get("severity", "Unknown") for a in records)),
        ("Incidents by type", Counter(
            kind.replace("_", " ") for a in records
            if isinstance(kind := a.get("details", {}).get("accident_type"), str)
            and kind.strip() and kind.strip().casefold() != "unknown"
        )),
        ("Involved vehicles per incident", Counter(
            str(count) for a in records
            if isinstance(count := a.get("details", {}).get("vehicles_involved"), int)
            and not isinstance(count, bool) and count >= 0
        )),
        ("Notification outcomes", Counter(status_of(a) for a in records)),
    ]
    for start in (0, 2):
        for col, (title, counts) in zip(st.columns(2), charts[start:start+2]):
            with col.container(border=True):
                st.subheader(title)
                if counts:
                    st.bar_chart([{"Category": key, "Count": count} for key, count in sorted(counts.items())],
                                 x="Category", y="Count")
                    with st.expander(f"View {title.lower()} as a table"):
                        st.dataframe([{"Category": key, "Count": count} for key, count in sorted(counts.items())],
                                     hide_index=True)
                else:
                    st.caption("No saved incident data.")
    values = [{"Run": f"{source_name(folder, summary)} · {folder.name[:8]}",
               "Processing FPS": summary["processing_fps"]} for folder, summary in measured[:15]
              if summary.get("processing_fps") is not None]
    if values:
        st.subheader("Processing performance")
        st.bar_chart(values, x="Run", y="Processing FPS")


def show_video_metrics(run):
    summary = read_json(run / "analysis.json", {})
    source = next((p for p in run.glob("upload_*.*") if not p.stem.endswith("_annotated")), None)
    if source:
        cap = cv2.VideoCapture(str(source))
        try:
            fps, frames, width, height = (cap.get(k) for k in
                    (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        clip_stats = {"File size": f"{source.stat().st_size / 1048576:.2f} MB",
                      "Duration": f"{frames/fps:.2f} s" if fps > 0 and frames > 0 else "Unavailable",
                      "Resolution": f"{int(width)} × {int(height)}" if width > 0 and height > 0 else "Unavailable",
                      "Frame rate": f"{fps:.2f} FPS" if fps > 0 else "Unavailable"}
        for col, (key, value) in zip(st.columns(4), clip_stats.items()):
            col.metric(key, value)
    if summary:
        for col, key, title, suffix in zip(st.columns(3),
                ("frames", "processing_seconds", "processing_fps"),
                ("Frames processed", "Elapsed", "Processing FPS"), ("", " s", "")):
            value = summary.get(key)
            col.metric(title, "Unavailable" if value is None else f"{value:,.0f}{suffix}" if key == "frames" else f"{value:.2f}{suffix}")


def show_history(sessions, show_alert):
    st.header("Incident History")
    query = st.text_input("Search by incident ID, video, or type").casefold()
    severity = st.selectbox("Severity", ["All", "SERIOUS", "MODERATE", "MINOR", "NORMAL"])
    matches = []
    # Run directory names are random IDs. Use the saved report time for chronology.
    def report_time(session):
        report = session[0] / "alerts.json"
        return report.stat().st_mtime_ns if report.is_file() else 0

    for folder, summary, alerts in sorted(sessions, key=report_time, reverse=True):
        source = source_name(folder, summary)
        for alert in sorted(alerts, key=lambda a: a.get("timestamp_sec") or 0, reverse=True):
            event = alert.get("details", {}).get("accident_type", "Unknown").replace("_", " ")
            if query not in f"{source} {event} {alert.get('incident_id', '')}".casefold():
                continue
            if severity != "All" and alert.get("severity") != severity:
                continue
            matches.append((source, event, alert))
    if not matches:
        st.info("No saved incidents match this search.")
        return
    st.caption("Newest saved analysis first · latest incident first within each video")
    selected = st.selectbox("Incident details", range(len(matches)),
                            format_func=lambda i: f"{matches[i][0]} · {matches[i][2].get('timestamp_sec', 0):.2f} s")
    alert = matches[selected][2]
    with st.expander("Review incident", expanded=True):
        show_alert(alert, {})
        st.download_button("Download incident JSON", json.dumps(alert, indent=2), "incident.json")
    st.dataframe([{"Incident": a.get("incident_id"), "Video": s, "Type": e,
                   "Severity": a.get("severity"), "Vehicles": a.get("details", {}).get("vehicles_involved"),
                   "Video time (s)": a.get("timestamp_sec"), "Evidence": bool(a.get("evidence") and Path(a["evidence"]).is_file()),
                   "Notification": status_of(a)} for s, e, a in matches], hide_index=True)



def show_response_timeline(alerts):
    if not alerts:
        st.info("Analyze a clip to see the response steps for its incidents. Past calls are listed below.")
        return
    selection = st.selectbox("Incident", range(len(alerts)),
                             format_func=lambda i: f"{alerts[i]['severity']} · {alerts[i]['timestamp_sec']:.2f} s")
    alert = alerts[selection]
    details = alert.get("details", {})
    location = details.get("location") or {}
    call = alert.get("bolna_demo_call") or {}
    steps = [
        ("Accident detected", f"Video time {alert['timestamp_sec']:.2f} s"),
        ("Severity assessed", alert["severity"].title()),
        ("Evidence", "Saved image available" if alert.get("evidence") and Path(alert["evidence"]).is_file() else "Image unavailable"),
        ("Camera location", f"{location.get('label') or 'Camera'} · {location.get('latitude')}, {location.get('longitude')}" if location.get("status") == "identified" else "Unavailable"),
        ("Bolna notification", status_of(alert)),
        ("Outcome recorded", "Execution ID " + str(call["execution_id"]) if call.get("execution_id")
         else "Call status saved" if call else "No call record"),
    ]
    with st.container(border=True):
        for name, value in steps:
            st.write(f"**{name}** · {value}")
    if message := call.get("user_data", {}).get("incident_message"):
        with st.expander("Prepared call message"):
            st.write(message)


REVIEWED_EVIDENCE = {
    "video101_frame69_2.8s_MODERATE_0.55.jpg": ("SERIOUS", "video101 · 2.8 s · rollover evidence"),
    "video101_frame84_3.4s_MODERATE_0.55.jpg": ("SERIOUS", "video101 · 3.4 s · rollover evidence"),
    "video101_frame87_3.5s_MODERATE_0.55.jpg": ("SERIOUS", "video101 · 3.5 s · rollover evidence"),
    "video147_frame121_4.0s_NORMAL.jpg": ("MODERATE", "video147 · 4.0 s · collision evidence"),
    **{
        f"video111_frame{frame}_{seconds}s_NORMAL_{score}.jpg":
            ("SERIOUS", f"video111 · {seconds} s · rollover aftermath")
        for frame, seconds, score in (
            (636, "25.4", "0.07"), (637, "25.5", "0.07"), (641, "25.6", "0.08"),
            (642, "25.7", "0.10"), (650, "26.0", "0.07"), (655, "26.2", "0.07"),
            (662, "26.5", "0.07"), (666, "26.6", "0.08"), (669, "26.8", "0.07"),
            (697, "27.9", "0.07"), (897, "35.9", "0.12"),
        )
    },
}


def evidence_severity(photo, alert):
    """Use the report label first, then the severity stamped on older filenames."""
    if severity := alert.get("severity"):
        return severity.upper()
    if photo.name in REVIEWED_EVIDENCE:
        return REVIEWED_EVIDENCE[photo.name][0]
    match = re.search(r"_(SERIOUS|MODERATE|MINOR|NORMAL)(?:_\d+(?:\.\d+)?)?$",
                      photo.stem, flags=re.IGNORECASE)
    if not match or match.group(1).upper() == "NORMAL":
        # Older exports stamped individual frames NORMAL even in crash footage.
        # A filename alone cannot establish a verified normal incident record.
        return None
    return match.group(1).upper()


def gallery_severity(photo, alert):
    return evidence_severity(photo, alert)


def show_gallery(sessions, active):
    catalog = {}
    for folder, summary, alerts in sessions:
        photos = {}
        for alert in alerts:
            value = alert.get("evidence")
            if value and (photo := Path(value)).is_file():
                photos[photo.name] = (photo, alert)
        folders = [folder / "evidence"]
        if folder == Path("output"):
            folders.append(folder / "all_evidence")
        for directory in folders:
            if directory.is_dir():
                for photo in directory.iterdir():
                    if photo.is_file() and photo.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        photos.setdefault(photo.name, (photo, {}))
        if photos:
            label = "Legacy evidence archive" if folder == Path("output") else source_name(folder, summary)
            catalog[folder] = (label, list(photos.values()))
    if not catalog:
        st.info("Evidence photos will appear here after an incident is supported.")
        return
    choices = [None, *catalog]
    selected = st.selectbox("Video session", choices, index=choices.index(active) if active in choices else 0,
                            format_func=lambda p: "All videos" if p is None else f"{catalog[p][0]} · {p.name[:8]}")
    if selected is None:
        combined = {}
        # Prefer a copy with an incident report when the archive has another copy.
        sources = (items for folder, (_, items) in catalog.items() if folder != active)
        for items in sources:
            for photo, alert in items:
                previous = combined.get(photo.name)
                if previous is None or (alert and not previous[1]):
                    combined[photo.name] = (photo, alert)
        source_photos = combined.values()
    else:
        source_photos = catalog[selected][1]
    severity = st.selectbox("Estimated severity", ["All", "SERIOUS", "MODERATE", "MINOR"])
    incident = st.text_input("Filter by incident ID")
    photos = [(p, a) for p, a in source_photos if
              (severity == "All" or severity == gallery_severity(p, a)) and incident in str(a.get("incident_id") or "")]
    if not photos:
        st.info("No evidence matches these filters.")
        return
    photos.sort(key=lambda pair: pair[0].stat().st_mtime, reverse=True)
    pages = (len(photos) + 23) // 24
    filters = (str(selected), severity, incident)
    if st.session_state.get("evidence_page_filters") != filters:
        st.session_state.evidence_page = 0
        st.session_state.evidence_page_filters = filters
    st.session_state.evidence_page = min(st.session_state.get("evidence_page", 0), pages-1)
    page = st.selectbox("Archive page", range(pages), key="evidence_page",
                        format_func=lambda n: f"{n+1} of {pages}")
    photos = photos[page*24:(page+1)*24]
    with st.container(key="evidence_gallery"):
        for start in range(0, len(photos), 3):
            for col, (photo, alert) in zip(st.columns(3), photos[start:start+3]):
                with col.container(border=True):
                    caption = (f"{alert['severity'].title()} · {alert['timestamp_sec']:.2f} s · "
                               f"{alert.get('details', {}).get('vehicles_involved', 'Unknown')} vehicles"
                               if alert else " · ".join(filter(None, (evidence_severity(photo, alert), photo.name))))
                    if not alert and photo.name in REVIEWED_EVIDENCE:
                        reviewed_severity, description = REVIEWED_EVIDENCE[photo.name]
                        caption = f"{reviewed_severity.title()} · {description}"
                    st.image(str(photo), caption=caption, width="stretch")
                    st.download_button("Download evidence", photo.read_bytes(), photo.name,
                                       key=f"download_{photo}", help=caption)


    def next_evidence_page():
        st.session_state.evidence_page = min(st.session_state.evidence_page + 1, pages - 1)
        st.session_state.evidence_scroll_pending = True

    def previous_evidence_page():
        st.session_state.evidence_page = max(st.session_state.evidence_page - 1, 0)
        st.session_state.evidence_scroll_pending = True

    previous, next_page = st.columns(2)
    previous.button("Previous page", key="previous_evidence_page", disabled=page == 0,
                    on_click=previous_evidence_page)
    with next_page.container(horizontal=True, horizontal_alignment="right"):
        st.button("Next page", key="next_evidence_page", disabled=page >= pages-1,
                  on_click=next_evidence_page)


    if st.session_state.pop("evidence_scroll_pending", False):
        st.html("""
            <script>
            (() => {
                let attempts = 0;
                function scrollToGallery() {
                    const gallery = document.querySelector(".st-key-evidence_gallery");
                    if (gallery) {
                        gallery.style.scrollMarginTop = "70px";
                        gallery.tabIndex = -1;
                        gallery.setAttribute("role", "region");
                        gallery.setAttribute("aria-label", "Evidence gallery");
                        gallery.scrollIntoView({behavior: "instant", block: "start"});
                        gallery.focus({preventScroll: true});
                    } else if (++attempts < 30) {
                        requestAnimationFrame(scrollToGallery);
                    }
                }
                requestAnimationFrame(() => requestAnimationFrame(scrollToGallery));
            })();
            </script>
        """, unsafe_allow_javascript=True)
