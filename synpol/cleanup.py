"""Conservative inference-only suppression of near-identical detections."""
import numpy as np


def iou(a, b):
    area = max(0., min(a[2], b[2])-max(a[0], b[0]))*max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/union if union > 0 else 0.


def keep_detections(detections, embeddings):
    # No GT identity, anomaly label or scenario name is consulted.
    ordered = sorted(range(len(detections)), key=lambda i: (-detections[i].score, i))
    kept, removed = [], []
    for i in ordered:
        d = detections[i]
        match = None
        for j in kept:
            norm = np.linalg.norm(embeddings[i])*np.linalg.norm(embeddings[j])
            similarity = float(embeddings[i]@embeddings[j])/norm if norm > 0 else 0.
            if d.cls == detections[j].cls and iou(d.bbox, detections[j].bbox) > .95 and similarity > .995:
                match = j
                break
        if match is None:
            kept.append(i)
        else:
            removed.append((i, match))
    return sorted(kept), removed
