"""Shared classification and short-lived box tracking for the webcam demo."""

import numpy as np
import torch


@torch.inference_mode()
def predict_probabilities(model, images, tta=False):
    probabilities = torch.softmax(model(images), dim=1)
    if tta:
        flipped = torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
        probabilities = (probabilities + flipped) / 2
    return probabilities


def clip_face_box(xmin, ymin, width, height, image_width, image_height):
    """Clip both original endpoints; a clipped start must not move the end and x1 <= x2, y1 <= y2."""
    x1 = max(0, min(image_width, int(xmin * image_width)))
    y1 = max(0, min(image_height, int(ymin * image_height)))
    x2 = max(x1, min(image_width, int((xmin + width) * image_width)))
    y2 = max(y1, min(image_height, int((ymin + height) * image_height)))
    return (x1, y1, x2, y2)


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1)


class FaceSmoother:
    """EMA per spatial track; IDs are temporary, not identity recognition.

    Crossing/occluded faces can still be mismatched; alpha=1 disables smoothing.
    """

    def __init__(self, alpha=0.4, max_gap=5, min_iou=0.3):
        if not 0 < alpha <= 1:
            raise ValueError("Smoothing alpha must be in (0, 1]")
        self.alpha, self.max_gap, self.min_iou = alpha, max_gap, min_iou
        self.tracks = []

    def update(self, boxes, probabilities):
        if len(boxes) != len(probabilities):
            raise ValueError("One probability vector is required per box")
        for track in self.tracks:
            track["age"] += 1
        self.tracks = [track for track in self.tracks if track["age"] <= self.max_gap]
        candidates = sorted(
            ((box_iou(box, track["box"]), i, j)
             for i, box in enumerate(boxes) for j, track in enumerate(self.tracks)), reverse=True)
        matches, used_tracks = {}, set()
        for overlap, i, j in candidates:
            if overlap >= self.min_iou and i not in matches and j not in used_tracks:
                matches[i] = j
                used_tracks.add(j)
        result = []
        for i, (box, probability) in enumerate(zip(boxes, probabilities)):
            probability = np.asarray(probability).copy()
            if i in matches:
                track = self.tracks[matches[i]]
                probability = self.alpha * probability + (1 - self.alpha) * track["probability"]
                track.update(box=box, probability=probability, age=0)
            else:
                self.tracks.append({"box": box, "probability": probability, "age": 0})
            result.append(probability)
        return result
