"""Draw recorded detections and incident metadata on the playback copy only."""
import cv2

GREEN = (70, 210, 75)
CYAN = (240, 225, 50)
SERIOUS = (30, 35, 245)
MODERATE = (0, 155, 255)


def box(frame, bounds, label, color, thickness=2):
    h, w = frame.shape[:2]
    x, y, right, bottom = map(int, bounds)
    cv2.rectangle(frame, (x, y), (right, bottom), color, thickness)
    scale = max(.40, min(.70, w / 1250))
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(w-tw-6, x))
    y = min(h-base-2, max(th+4, y-3))
    cv2.rectangle(frame, (x, y-th-3), (x+tw+5, y+base), color, -1)
    cv2.putText(frame, label, (x+2, y), 0, scale, (15, 20, 25), 1, cv2.LINE_AA)


def draw_incident(frame, event, severity):
    color = {"SERIOUS": SERIOUS, "MODERATE": MODERATE}.get(severity, GREEN)
    x, y, right, bottom = map(int, event.region)
    # Corner brackets mark the incident extent without labeling traffic inside it.
    for xx, sx in ((x, 1), (right, -1)):
        for yy, sy in ((y, 1), (bottom, -1)):
            cv2.line(frame, (xx, yy), (xx+sx*12, yy), color, 4)
            cv2.line(frame, (xx, yy), (xx, yy+sy*12), color, 4)
    for obj in event.participants:
        box(frame, obj.bbox, f"{obj.class_name} #{obj.track_id}",
            CYAN if obj.class_name == "person" else color, 3)


def event_caption(frame, lines):
    h, w = frame.shape[:2]
    for i, line in enumerate(lines):
        scale = min(.65, (w-12) / max(1, cv2.getTextSize(line, 0, 1, 1)[0][0]))
        y = h-9-(len(lines)-1-i)*24
        cv2.rectangle(frame, (0, y-18), (w, y+6), (25, 22, 18), -1)
        cv2.putText(frame, line, (5, y), 0, scale, CYAN if i else (245,245,245), 1, cv2.LINE_AA)
