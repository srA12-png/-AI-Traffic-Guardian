"""Shared production settings for dashboard and command-line analysis."""
import os

DEFAULT_ACCIDENT_CHECKPOINT = "D:/CCAI_Training/runs/cctv_research_batch4/weights/best.pt"


def configure_detection(config, *, live=False):
    collision = config.setdefault("collision", {})
    collision["rollover_checkpoint"] = os.environ.get(
        "CCAI_ROLLOVER_CHECKPOINT", DEFAULT_ACCIDENT_CHECKPOINT)
    collision["motorcycle_occlusion_recovery"] = True
    collision["rollover_pose_recovery"] = True
    # Experimental candidates are not promoted to production without validation.
    collision["independent_regions"] = os.environ.get("CCAI_VALIDATE_REGIONS") == "1" and not live
    return config
