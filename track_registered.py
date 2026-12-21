"""Enroll fixed IDs and annotate videos or camera streams with GMT + CLIP-ReID."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Condition, Event, Thread
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "detectron2"), str(ROOT / "third_party" / "CenterNet2")]

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from centernet.config import add_centernet_config
from gtr.config import add_gtr_config
from gtr.tracking.clip_reid import ClipReIDEncoder
from gtr.tracking.registered_reid import CameraTracker, IdentityGallery, checkpoint_digest, save_identity


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def probability(value):
    value = float(value)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("Expected a value in (0, 1]")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/VISION_clipreid_test.yaml")
    parser.add_argument("--device", help="Override the device from the config, e.g. cuda:0 or cpu")
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser("register", help="Create a fixed ID from cropped person images")
    register.add_argument("--gallery", type=Path, required=True)
    register.add_argument("--id", type=positive, required=True)
    register.add_argument("--crop", type=Path, nargs="+", required=True)

    run = commands.add_parser("run", help="Track and annotate one or more sources")
    run.add_argument("--gallery", type=Path, required=True)
    run.add_argument("--source", action="append", required=True, help="Video, webcam number or stream URL; repeat per camera")
    run.add_argument("--output", type=Path, required=True, help="New directory for MP4 and CSV files")
    run.add_argument("--roi", action="append", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                     help="Crop the detector input; give one rectangle for each source")
    run.add_argument("--input-size", type=positive, default=960, help="Detector's longest side in pixels")
    run.add_argument("--detect-every", type=positive, default=3, help="Run GMT every N processed frames")
    run.add_argument("--max-frames", type=positive, help="Stop after N processed frames per source")
    run.add_argument("--score-threshold", type=probability, default=0.5)
    run.add_argument("--identity-threshold", type=probability, default=0.80)
    run.add_argument("--margin", type=probability, default=0.06)
    run.add_argument("--confirmations", type=positive, default=3)
    run.add_argument("--retry-every", type=positive, default=24, help="Recheck an unknown track after N frames")
    run.add_argument("--verify-every", type=positive, default=36, help="Recheck an assigned ID after N frames")
    args = parser.parse_args()
    if args.command == "run" and args.roi and len(args.roi) != len(args.source):
        parser.error("Pass one --roi per --source")
    return args


def load_config(args):
    cfg = get_cfg()
    add_centernet_config(cfg)
    add_gtr_config(cfg)
    cfg.merge_from_file(str(args.config))
    if args.device:
        cfg.MODEL.DEVICE = args.device
    cfg.MODEL.WEIGHTS = str(ROOT / cfg.MODEL.WEIGHTS)
    cfg.VIDEO_TEST.CLIP_REID.WEIGHTS = str(ROOT / cfg.VIDEO_TEST.CLIP_REID.WEIGHTS)
    cfg.VIDEO_TEST.CLIP_REID.ENABLED = True
    cfg.freeze()
    return cfg


def register_identity(args, cfg, encoder, digest):
    samples = []
    for path in args.crop:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode enrollment crop: {path}")
        height, width = image.shape[:2]
        if height < 40 or width < 14:
            raise ValueError(f"Enrollment crop is too small: {path}")
        box = torch.tensor([[0, 0, width, height]], device=cfg.MODEL.DEVICE, dtype=torch.float32)
        embedding = encoder(torch.from_numpy(image).permute(2, 0, 1), box)[0].cpu().numpy()
        if not np.isfinite(embedding).all() or not embedding.any():
            raise ValueError(f"Invalid enrollment embedding: {path}")
        samples.append(embedding)
    path = save_identity(args.gallery, args.id, np.stack(samples), digest)
    print(f"ID {args.id} registered from {len(samples)} crop(s) in {path}", flush=True)


class VideoSource:
    def __init__(self, uri):
        is_camera = uri.isdecimal() and not Path(uri).is_file()
        self.live = is_camera or uri.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        self.capture = cv2.VideoCapture(int(uri) if is_camera else uri)
        if not self.capture.isOpened():
            self.capture.release()
            raise OSError(f"Cannot open video source: {uri}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if np.isfinite(fps) and fps > 0 else 25.0
        self.frames = 0
        self.started = time.monotonic()
        if self.live:
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.condition = Condition()
            self.stop = Event()
            self.latest = None
            self.finished = False
            self.reader = Thread(target=self._read_latest, daemon=True)
            self.reader.start()

    def _read_latest(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self.condition:
                    self.latest = frame, time.monotonic() - self.started
                    self.condition.notify()
        finally:
            self.capture.release()
            with self.condition:
                self.finished = True
                self.condition.notify()

    def read(self):
        if self.live:
            with self.condition:
                ready = self.condition.wait_for(lambda: self.latest is not None or self.finished, timeout=10)
                if not ready:
                    raise TimeoutError("No frame received from the live source for 10 seconds")
                item, self.latest = self.latest, None
                return item
        ok, frame = self.capture.read()
        if not ok:
            return None
        timestamp = self.frames / self.fps
        self.frames += 1
        return frame, timestamp

    def close(self):
        if self.live:
            self.stop.set()
            self.reader.join(timeout=1)
        else:
            self.capture.release()


class AnnotatedOutput:
    def __init__(self, directory, name, fps, shape):
        self.video_path = directory / f"{name}.mp4"
        self.csv_path = directory / f"{name}.csv"
        self.temp_video = self.video_path.with_suffix(".part.mp4")
        self.temp_csv = self.csv_path.with_suffix(".part.csv")
        height, width = shape[:2]
        scale = min(1, 1280 / width)
        self.size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        self.csv_file = self.temp_csv.open("x", newline="", encoding="utf-8")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["frame", "time_sec", "track_id", "person_id", "x1", "y1", "x2", "y2", "detected", "last_cosine"])
        try:
            self.encoder = subprocess.Popen([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                "-pixel_format", "bgr24", "-video_size", f"{self.size[0]}x{self.size[1]}",
                "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", "veryfast", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.temp_video),
            ], stdin=subprocess.PIPE)
        except OSError:
            self.csv_file.close()
            self.temp_csv.unlink()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.encoder.stdin.close()
        except BrokenPipeError:
            pass
        status = self.encoder.wait()
        self.csv_file.close()
        if status == 0 and exc_type is None:
            self.temp_video.replace(self.video_path)
            self.temp_csv.replace(self.csv_path)
            print(f"Saved {self.video_path} and {self.csv_path}", flush=True)
        else:
            for path in (self.temp_video, self.temp_csv):
                if path.exists():
                    path.unlink()
            if exc_type is None:
                raise OSError(f"FFmpeg failed with exit code {status}")

    def write(self, image, tracks, index, timestamp, camera):
        height, width = image.shape[:2]
        frame = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        scale = np.array([self.size[0] / width, self.size[1] / height] * 2)
        for track in tracks:
            box = np.clip(track.predict(index), 0, [width - 1, height - 1, width - 1, height - 1])
            if not (box[2:] > box[:2]).all():
                continue
            x1, y1, x2, y2 = np.rint(box * scale).astype(int)
            known = track.person_id is not None
            color = (125, 212, 60) if known else (39, 169, 244)
            label = f"ID {track.person_id}" if known else f"NEW T{track.track_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            label_x = max(0, min(x1, self.size[0] - label_w - 10))
            label_y = min(self.size[1] - 2, max(label_h + 8, y1))
            cv2.rectangle(frame, (label_x, label_y - label_h - 8), (label_x + label_w + 9, label_y), color, -1)
            cv2.putText(frame, label, (label_x + 4, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (22, 29, 25), 1, cv2.LINE_AA)
            self.csv.writerow([index + 1, f"{timestamp:.3f}", track.track_id, track.person_id, *np.round(box, 2),
                               int(track.last_seen == index), track.identity_score])

        headline = f"Camera {camera}  |  {timestamp:05.2f} s"
        cv2.rectangle(frame, (12, 12), (234, 42), (20, 24, 30), -1)
        cv2.putText(frame, headline, (21, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 244, 247), 1, cv2.LINE_AA)
        self.encoder.stdin.write(frame.tobytes())


def detect(model, image, size, score, roi, camera, camera_count):
    x, y = 0, 0
    if roi is not None:
        x, y, width, height = roi
        image = image[y:y + height, x:x + width]
    height, width = image.shape[:2]
    ratio = min(1.0, size / max(height, width))
    scaled = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))), interpolation=cv2.INTER_AREA)
    if model.input_format == "RGB":
        scaled = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
    inputs = [{"image": torch.from_numpy(scaled).permute(2, 0, 1).contiguous(), "height": height, "width": width}]
    detections = model.inference(inputs, camera_count, None, camera, do_postprocess=True)[0]["instances"]
    keep = (detections.scores >= score) & (detections.pred_classes == 0)
    boxes = detections.pred_boxes.tensor[keep].cpu().numpy()
    boxes = np.clip(boxes, 0, np.array([width - 1, height - 1, width - 1, height - 1], dtype=np.float32))
    boxes = boxes[(boxes[:, 2:] - boxes[:, :2] >= 2).all(axis=1)]
    return boxes + np.array([x, y, x, y], dtype=np.float32)


@torch.inference_mode()
def run(args, cfg, encoder, digest):
    if shutil.which("ffmpeg") is None:
        raise OSError("FFmpeg with libx264 is required to export MP4")
    gallery = IdentityGallery(args.gallery, digest, args.identity_threshold, args.margin)
    model = build_model(cfg).eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    args.output.mkdir(parents=True, exist_ok=False)
    sources = []
    with ExitStack() as resources:
        for index, uri in enumerate(args.source, start=1):
            source = VideoSource(uri)
            resources.callback(source.close)
            tracker = CameraTracker(gallery, args.detect_every * 3, 0.20, args.confirmations,
                                    args.retry_every, args.verify_every)
            roi = args.roi[index - 1] if args.roi else None
            sources.append((index, source, tracker, roi))

        writers = {}
        counts = dict.fromkeys(range(1, len(sources) + 1), 0)
        active = sources[:]
        start = time.monotonic()
        while active:
            ready = []
            for camera, source, tracker, roi in active:
                if args.max_frames is not None and counts[camera] >= args.max_frames:
                    continue
                sample = source.read()
                if sample is None:
                    if counts[camera] == 0:
                        raise OSError(f"Camera {camera} produced no frames")
                    continue
                image, timestamp = sample
                if camera not in writers:
                    if roi is not None:
                        x, y, w, h = roi
                        height, width = image.shape[:2]
                        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                            raise ValueError(f"ROI for camera {camera} is outside its image")
                    writers[camera] = resources.enter_context(
                        AnnotatedOutput(args.output, f"camera_{camera}", source.fps, image.shape)
                    )

                frame = counts[camera]
                if frame % args.detect_every == 0:
                    boxes = detect(model, image, args.input_size, args.score_threshold, roi, camera - 1, len(sources))
                    tracker.update(frame, boxes)
                    due = tracker.due(frame)
                    if due:
                        crops = torch.as_tensor(np.stack([track.box for track in due]), device=model.device)
                        features = encoder(torch.from_numpy(image).permute(2, 0, 1), crops)
                        tracker.apply_embeddings(frame, due, features.cpu().numpy())

                writers[camera].write(image, tracker.visible, frame, timestamp, camera)
                counts[camera] += 1
                if counts[camera] % 40 == 0:
                    print(f"Camera {camera}: processed {counts[camera]} frames", flush=True)
                ready.append((camera, source, tracker, roi))
            active = ready
        print(f"Processed {sum(counts.values())} frames in {time.monotonic() - start:.1f}s", flush=True)


def main():
    args = parse_args()
    cfg = load_config(args)
    weights = cfg.VIDEO_TEST.CLIP_REID.WEIGHTS
    digest = checkpoint_digest(weights)
    encoder = ClipReIDEncoder(weights, cfg.VIDEO_TEST.CLIP_REID.BATCH_SIZE, "BGR")
    if args.command == "register":
        register_identity(args, cfg, encoder, digest)
    else:
        run(args, cfg, encoder, digest)


if __name__ == "__main__":
    main()
