"""Accident detection components, loaded when first used."""
from importlib import import_module

_MODULES = {
    "detector": ("ObjectDetector", "DetectionResult"),
    "tracker": ("TrajectoryTracker", "TrackInfo"),
    "collision_detector": ("CollisionDetector", "TrackedObject", "CollisionEvent"),
    "crowd_analyzer": ("CrowdAnalyzer", "CrowdResult"),
    "severity_classifier": ("SeverityClassifier", "SeverityResult"),
    "pipeline": ("AccidentDetectionPipeline",),
}
__all__ = [name for names in _MODULES.values() for name in names]


def __getattr__(name):
    for module, names in _MODULES.items():
        if name in names:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)
