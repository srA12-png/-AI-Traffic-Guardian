"""Exercise the dashboard upload and archive transition without an outbound call."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.utils import ALERT_DETECTOR_REVISION


class DashboardTests(unittest.TestCase):
    def test_new_upload_moves_previous_photo_to_archive(self):
        project = Path.cwd()
        with tempfile.TemporaryDirectory() as folder, patch(
            "dotenv.dotenv_values",
            return_value={
                "BOLNA_SIMULATION_MODE": "false", "BOLNA_DEMO_RECIPIENT_PHONE": "+15550001111",
                "BOLNA_API_KEY": "mock-key", "BOLNA_AGENT_ID": "mock-agent",
            },
        ):
            os.chdir(folder)
            try:
                Path("config").mkdir()
                Path("config/config.yaml").write_bytes((project / "config/config.yaml").read_bytes())

                def analyze(pipeline, video, output, *, on_evidence, on_alert, on_progress=None):
                    self.assertEqual(pipeline.config["emergency"]["bolna"]["BOLNA_SIMULATION_MODE"], "true")
                    output = Path(output)
                    alerts = []
                    if "crash" in Path(video).name:
                        photo = output / "evidence" / "crash.jpg"
                        photo.parent.mkdir()
                        cv2.imwrite(str(photo), np.zeros((16, 16, 3), np.uint8))
                        alert = {
                            "detector_revision": ALERT_DETECTOR_REVISION,
                            "severity": "SERIOUS", "timestamp_sec": 4.0, "frame_idx": 120,
                            "details": {"description": "Two-car crash", "location": {}},
                            "evidence": str(photo), "incident_id": "test",
                        }
                        alerts.append(alert)
                        on_evidence(alert)
                        alert["bolna_demo_call"] = {"status": "simulated"}
                        on_alert(alert)
                    (output / "alerts.json").write_text(json.dumps(alerts))
                    return alerts

                with patch("src.control_room_access.require_control_room"), patch("src.pipeline.AccidentDetectionPipeline.process_video", autospec=True, side_effect=analyze):
                    app = AppTest.from_file(str(project / "app.py")).run()
                    self.assertEqual([b.label for b in app.sidebar.button],
                                     ["Analyze again"])
                    app.sidebar.get("file_uploader")[0].upload("crash.mp4", b"mock").run()
                    self.assertFalse(list(app.exception))
                    self.assertEqual(app.radio[0].value, "Video Analysis")
                    self.assertTrue(app.get("image"))
                    app.sidebar.get("file_uploader")[0].upload("normal.mp4", b"mock").run()
                    self.assertFalse(app.get("image"))
                    self.assertFalse(list(app.exception))
                    app.radio[0].set_value("Evidence Gallery").run()
                    self.assertFalse(list(app.exception))
                    self.assertTrue(app.get("image"))
            finally:
                os.chdir(project)


if __name__ == "__main__":
    unittest.main()
