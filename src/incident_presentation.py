"""Browser playback copies and downloadable incident summaries."""
from io import BytesIO
from pathlib import Path
import subprocess
import re
from functools import lru_cache
from uuid import uuid4
from xml.sax.saxutils import escape

import imageio_ffmpeg
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.dashboard_ui import status_of


@lru_cache(maxsize=64)
def _browser_ready_mp4(source, size, modified_ns):
    # Metadata only; reading the container does not decode the clip.
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(source)],
                           capture_output=True, text=True, errors="replace")
    streams = [line for line in probe.stderr.splitlines() if "Stream #" in line]
    video = [line for line in streams if "Video:" in line]
    return (len(video) == 1 and "Video: h264 " in video[0] and
            re.search(r"\byuv420p\b", video[0]) and
            all("Audio: aac " in line for line in streams if "Audio:" in line))


def playback_copy(source, role):
    """Create a browser-compatible preview once per immutable upload/run."""
    stat = source.stat()
    if role == "original" and source.suffix.lower() == ".mp4" and _browser_ready_mp4(source, stat.st_size, stat.st_mtime_ns):
        return source
    target = source.parent / f"preview_{role}_{stat.st_size}_{stat.st_mtime_ns}.mp4"
    if target.exists():
        return target
    temporary = target.with_name(f".{role}-{uuid4().hex}.mp4")
    try:
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-nostdin",
                        "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-movflags", "+faststart", str(temporary)],
                       check=True, capture_output=True)
        temporary.replace(target)
        return target
    finally:
        temporary.unlink(missing_ok=True)


def incident_pdf(alert):
    details = alert.get("details") or {}
    location = details.get("location") or {}
    participants = details.get("participants") or []
    count = details.get("vehicles_involved")
    if count is not None and details.get("vehicle_count_status") == "minimum_observed":
        count = f"At least {count}"
    seconds = alert.get("timestamp_sec")
    rows = [
        ("Incident ID", alert.get("incident_id")),
        ("Analysis status", alert.get("analysis_status")),
        ("Video timestamp", f"{seconds:.2f} s" if seconds is not None else None),
        ("Timestamp basis", details.get("timestamp_kind")),
        ("Accident type", details.get("accident_type")),
        ("Estimated severity", alert.get("severity")),
        ("Involved vehicles", count),
        ("Participant types", ", ".join(sorted({p["class_name"] for p in participants if p.get("class_name")}))),
        ("People near incident", (details.get("crowd") or {}).get("persons_in_zone")),
        ("Camera", location.get("label")),
        ("Coordinates", f"{location['latitude']}, {location['longitude']}" if location.get("status") == "identified" else None),
        ("Bolna notification", status_of(alert)),
    ]
    stream = BytesIO()
    doc = SimpleDocTemplate(stream, pagesize=A4, title="CCAI demonstration incident report",
                            author="En Setu", leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=34)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    story = [Paragraph("CCAI TRAFFIC GUARDIAN  /  EN SETU", styles["Heading3"]),
             Paragraph("Demonstration incident report", styles["Title"]), Spacer(1, 9)]
    table = Table([[Paragraph(k, body), Paragraph(escape(str(v)) if v is not None and v != "" else "Unavailable", body)]
                   for k, v in rows], colWidths=[145, 350])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f3fa")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LINEBELOW", (0, 0), (-1, -1), .4, colors.lightgrey)]))
    story.extend([table, Spacer(1, 12), Paragraph("Recorded evidence", styles["Heading3"])])
    photo = Path(alert.get("evidence") or "")
    if photo.is_file():
        picture = Image(str(photo))
        picture._restrictSize(480, 225)
        story.append(picture)
    else:
        story.append(Paragraph("Evidence image unavailable.", body))
    story.append(Paragraph("Severity is a visual estimate. Ambulance dispatch confirmation is unavailable.", body))
    doc.build(story)
    return stream.getvalue()
