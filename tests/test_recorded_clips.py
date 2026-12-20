"""Opt-in regression tests using the original Ledathon clips."""
import os
from pathlib import Path
import tempfile
import unittest

import yaml

from src.demo_receiver import demo_receiver
from src.pipeline import AccidentDetectionPipeline


@unittest.skipUnless(os.getenv("CCAI_VIDEO_DIR"), "Set CCAI_VIDEO_DIR to run recorded-video tests")
class RecordedClipTests(unittest.TestCase):
    def test_original_crashes_and_parked_bikes(self):
        clips = Path(os.environ["CCAI_VIDEO_DIR"])
        cases = [
            (clips / "video101.mp4", (4.0, 5.2), "visual_rotation_and_sustained_pose"),
            (clips / "video102.mp4", (3.7, 4.4), "temporal_contact_and_visual_response"),
            (Path("data/demo/parked-bikes.mp4"), None, None),
        ]
        for clip, interval, trigger in cases:
            with self.subTest(clip=clip.name), tempfile.TemporaryDirectory() as temp, demo_receiver() as (endpoint, receipts):
                self.assertTrue(clip.is_file(), f"Missing demo clip: {clip}")
                cfg = yaml.safe_load(Path("config/config.yaml").read_text())
                cfg["emergency"].update(webhook_url=endpoint, single_demo_call=True,
                                        bolna={"BOLNA_SIMULATION_MODE": "true"})
                cfg["video"].update(archive_dir=str(Path(temp) / "evidence"), save_annotated=False)
                alerts = AccidentDetectionPipeline(cfg).process_video(str(clip), temp)
                serious = [a for a in alerts if a["severity"] == "SERIOUS"]
                if interval is None:
                    self.assertEqual((alerts, receipts), ([], {}))
                else:
                    self.assertEqual(len(serious), 1, serious)
                    self.assertEqual(len(receipts), 1)
                    alert = serious[0]
                    self.assertTrue(interval[0] <= alert["timestamp_sec"] <= interval[1], alert)
                    self.assertEqual(alert["details"]["trigger"], trigger)
                    self.assertEqual(alert["bolna_demo_call"]["status"], "simulated")
                    self.assertTrue(Path(alert["evidence"]).is_file())
