import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_identity(directory, person_id, embeddings, checkpoint):
    """Publish one complete gallery entry and preserve any previous entry."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{person_id}.npz"
    if destination.exists():
        raise FileExistsError(f"ID {person_id} already exists in {directory}")
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, embeddings=embeddings, checkpoint=checkpoint)
        # Windows rename and POSIX link both publish without replacing an existing ID.
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


class IdentityGallery:
    def __init__(self, directory, checkpoint, threshold, margin):
        self.entries = {}
        self.threshold = threshold
        self.margin = margin
        for path in sorted(directory.glob("*.npz")):
            person_id = int(path.stem)
            with np.load(path, allow_pickle=False) as entry:
                if entry["checkpoint"].item() != checkpoint:
                    raise ValueError(f"{path} uses a different CLIP-ReID checkpoint. Re-enroll this ID.")
                samples = entry["embeddings"].astype(np.float32)
            if (person_id < 1 or person_id in self.entries or samples.ndim != 2
                    or samples.shape[1] != 1280 or len(samples) == 0 or not np.isfinite(samples).all()):
                raise ValueError(f"Invalid gallery entry: {path}")
            norms = np.linalg.norm(samples, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError(f"Empty embedding in {path}")
            self.entries[person_id] = samples / norms
        if not self.entries:
            raise ValueError(f"Enroll at least one ID in {directory}")

    def match(self, embedding):
        ranked = sorted(
            ((float((samples @ embedding).max()), person_id) for person_id, samples in self.entries.items()),
            reverse=True,
        )
        best, person_id = ranked[0]
        if best < self.threshold or (len(ranked) > 1 and best - ranked[1][0] < self.margin):
            return None, best
        return person_id, best


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    last_seen: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    person_id: Optional[int] = None
    candidate: Optional[int] = None
    confirmations: int = 0
    contradictory: int = 0
    next_reid: int = 0
    identity_score: Optional[float] = None

    def predict(self, frame):
        box = self.box + self.velocity * (frame - self.last_seen)
        return box if (box[2:] > box[:2]).all() else self.box


class CameraTracker:
    """Maintain camera-local tracks and confirm global IDs against the gallery."""

    def __init__(self, gallery, max_gap, min_iou, confirmations, retry_every, verify_every):
        self.gallery = gallery
        self.max_gap = max_gap
        self.min_iou = min_iou
        self.confirmations = confirmations
        self.retry_every = retry_every
        self.verify_every = verify_every
        self.tracks = []
        self.visible = []
        self.next_id = 1

    def update(self, frame, boxes):
        self.tracks = [track for track in self.tracks if frame - track.last_seen <= self.max_gap]
        previously_visible = {track.track_id for track in self.visible}
        visible = [None] * len(boxes)
        if self.tracks and len(boxes):
            predictions = np.stack([track.predict(frame) for track in self.tracks])
            ious = box_iou(torch.from_numpy(predictions), torch.from_numpy(boxes)).numpy()
            valid = ious >= self.min_iou
            rows, cols = linear_sum_assignment(np.where(valid, 1 - ious, len(visible) + 1))
            for row, col in zip(rows, cols):
                if not valid[row, col]:
                    continue
                track = self.tracks[row]
                if track.track_id not in previously_visible or ious[row, col] < 0.35:
                    track.confirmations = 0
                    track.next_reid = frame
                gap = frame - track.last_seen
                if gap > 0:
                    track.velocity = 0.5 * track.velocity + 0.5 * (boxes[col] - track.box) / gap
                track.box = boxes[col]
                track.last_seen = frame
                visible[col] = track

        for index, track in enumerate(visible):
            if track is None:
                track = Track(self.next_id, boxes[index], frame)
                self.next_id += 1
                self.tracks.append(track)
                visible[index] = track
        self.visible = visible

    def due(self, frame):
        # A tiny crop provides too little evidence to confirm a fixed ID.
        return [track for track in self.visible if track.next_reid <= frame
                and track.box[2] - track.box[0] >= 14 and track.box[3] - track.box[1] >= 40]

    def apply_embeddings(self, frame, tracks, embeddings):
        claims = []
        for track, embedding in zip(tracks, embeddings):
            if not np.isfinite(embedding).all() or not embedding.any():
                continue
            candidate, score = self.gallery.match(embedding)
            track.identity_score = score
            if track.person_id is not None:
                if candidate == track.person_id:
                    track.contradictory = 0
                    track.next_reid = frame + self.verify_every
                    continue
                track.contradictory += 1
                if track.contradictory < 2:
                    track.next_reid = frame + 1
                    continue
                track.person_id = None
                track.candidate = None
                track.confirmations = 0
                track.contradictory = 0

            if candidate is None:
                track.candidate = None
                track.confirmations = 0
                track.next_reid = frame + self.retry_every
                continue
            track.confirmations = track.confirmations + 1 if track.candidate == candidate else 1
            track.candidate = candidate
            track.next_reid = frame + 1
            if track.confirmations >= self.confirmations:
                claims.append((score, track))

        # Allow the same person across cameras, with one active owner inside a camera.
        occupied = {track.person_id for track in self.tracks if track.person_id is not None}
        for _, track in sorted(claims, key=lambda claim: claim[0], reverse=True):
            if track.candidate in occupied:
                track.confirmations = 0
                track.next_reid = frame + self.retry_every
                continue
            track.person_id = track.candidate
            occupied.add(track.person_id)
            track.next_reid = frame + self.verify_every
