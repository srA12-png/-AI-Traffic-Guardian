"""Automatically refreshed response history from the persistent response store."""
import json
import streamlit as st
from src.response_tracker import history

@st.fragment(run_every="5s")
def response_tracker():
    st.subheader("Emergency response tracker")
    rows = history()
    if not rows:
        st.info("No hospital response has been recorded.")
        return
    incidents = list(dict.fromkeys(r["incident"] for r in reversed(rows)))
    selected = st.selectbox("Response incident", incidents)
    matching = [r for r in rows if r["incident"] == selected]
    st.caption("Reported demonstration responses. Ambulance GPS verification is unavailable.")
    for row in matching:
        with st.container(border=True):
            label = {"dispatch_reported": "Dispatch reported verbally", "en_route": "En route reported verbally", "arrived": "Arrival reported verbally"}.get(row["status"], row["status"].replace("_", " ").title())
            st.write(f"**{label}**")
            st.caption(f"{row['stamp']} · {row['mode']}")
            eta = json.loads(row["details"]).get("reported_eta_minutes")
            if eta is not None and row["status"] in {"dispatch_reported", "en_route", "arrived"}:
                st.write(f"Recipient-reported ETA · {eta} minutes")
