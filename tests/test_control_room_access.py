import hashlib
import os
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from src.control_room_access import login_guard


class AccessTests(unittest.TestCase):
    def setUp(self):
        login_guard()['failures'].clear()

    def tearDown(self):
        login_guard()['failures'].clear()

    def app(self):
        return AppTest.from_string('''
import streamlit as st
from src.control_room_access import require_control_room
require_control_room()
st.success('Authorized content')
''').run()

    def test_login_logout_and_expiry(self):
        with patch.dict(os.environ, {'CCAI_CONTROL_ROOM_SHA256':hashlib.sha256(b'test-password').hexdigest()}):
            app=self.app()
            self.assertFalse(app.success)
            app.text_input[0].set_value('test-password')
            app.button[0].click().run()
            self.assertTrue(app.success)
            app.session_state['control_room_last_active']=0
            app.run()
            self.assertFalse(app.success)
            app.text_input[0].set_value('test-password')
            app.button[0].click().run()
            app.sidebar.button[0].click().run()
            self.assertFalse(app.success)

    def test_limit_applies_across_browser_sessions(self):
        with patch.dict(os.environ, {'CCAI_CONTROL_ROOM_SHA256':hashlib.sha256(b'test-password').hexdigest()}):
            for _ in range(5):
                app=self.app()
                app.text_input[0].set_value('wrong')
                app.button[0].click().run()
            app=self.app()
            app.text_input[0].set_value('test-password')
            app.button[0].click().run()
            self.assertFalse(app.success)
            self.assertIn('Too many',app.error[0].value)
