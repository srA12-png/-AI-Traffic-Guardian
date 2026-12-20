"""Control-room access gate using a deployment-managed password hash."""
import hashlib
import hmac
import os
import time
import threading
import streamlit as st
from dotenv import dotenv_values

@st.cache_resource
def login_guard():
    return {'lock': threading.Lock(), 'failures': []}

def require_control_room():
    expected = os.environ.get("CCAI_CONTROL_ROOM_SHA256") or dotenv_values(".env").get("CCAI_CONTROL_ROOM_SHA256", "")
    if not expected:
        st.error("Control-room access requires CCAI_CONTROL_ROOM_SHA256 in the server configuration.")
        st.stop()
    now = time.time()
    if (st.session_state.get("control_room_authenticated") == expected
            and now - st.session_state.get('control_room_last_active', 0) < 1800
            and now - st.session_state.get('control_room_signed_in', 0) < 28800):
        st.session_state.control_room_last_active = now
        if st.sidebar.button('Sign out', key='control_room_sign_out'):
            st.session_state.pop('control_room_authenticated', None)
            st.rerun()
        return
    st.session_state.pop('control_room_authenticated', None)
    st.subheader("Control-room sign in")
    with st.form("control_room_login"):
        password = st.text_input("Access password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        guard = login_guard()
        with guard['lock']:
            guard['failures'] = [t for t in guard['failures'] if now - t < 60]
            blocked = len(guard['failures']) >= 5
            if not blocked:
                guard['failures'].append(now)
        if blocked:
            st.error('Too many sign-in attempts. Wait one minute before trying again.')
            st.stop()
        digest = hashlib.sha256(password.encode()).hexdigest()
        if hmac.compare_digest(digest, expected):
            st.session_state.control_room_authenticated = expected
            st.session_state.control_room_signed_in = now
            st.session_state.control_room_last_active = now
            st.rerun()
        st.error("Access denied")
    st.stop()
