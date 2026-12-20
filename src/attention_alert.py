"""Browser attention cue for newly confirmed incidents."""
from functools import lru_cache
from io import BytesIO
import math
import struct
import wave

import streamlit as st


@lru_cache(maxsize=1)
def alert_tone():
    rate = 22050
    samples = bytearray()
    # Three short, softly ramped tones at a moderate amplitude.
    for i in range(int(rate * 1.5)):
        phase = (i / rate) % .5
        envelope = max(0., min(1., phase / .015, (.3 - phase) / .025))
        value = int(7500 * envelope * math.sin(2 * math.pi * 880 * i / rate))
        samples.extend(struct.pack("<h", value))
    output = BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples)
    return output.getvalue()


def notify_incident(alert):
    incident_id = alert.get("incident_id")
    if not incident_id or alert.get("severity") not in {"SERIOUS", "MODERATE", "MINOR"}:
        return False
    notified = st.session_state.setdefault("attention_notified", set())
    if incident_id in notified:
        return False
    notified.add(incident_id)
    message = f"Accident detected · {alert['severity'].title()} · {alert['timestamp_sec']:.2f} s"
    st.toast(message, icon="🚨", duration="long")
    st.warning(message, icon="🚨")
    st.audio(alert_tone(), format="audio/wav", autoplay=True)
    st.caption("If your browser blocks automatic sound, press Play on the alert above.")
    return True
