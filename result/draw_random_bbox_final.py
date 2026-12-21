"""Draw GMT predictions on VisionTrack images in numeric filename order.

Default: frame 1 in TXT -> first image, frame 2 -> second image, etc.
Install: pip install opencv-python
Run: python draw_random_bbox.py
All frames: python draw_random_bbox.py --count 0
Original ground truth: --frame-mode filename --bbox-format xywh
If img1 contains extra images: --test-json path/to/test.json
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2

# ===== CONFIG: edit here if you prefer running directly from an IDE =====
INPUT_PATH = r"C:\Users\longnpp\Documents\Work\School\CapstoneProject\GMT\result\test\00003garden_View2"
OUTPUT_DIR = Path(__file__).resolve().parent / 'output_bbox'
NUM_IMAGES = 5  # 0 = all images with predictions
BBOX_FORMAT = "xyxy"  # GMT predictions; use xywh for original ground truth
FRAME_MODE = "index"  # index = 1-based sorted position; filename = original frame ID
TEST_JSON = None  # optional Path(r"C:\path\to\test.json")
RANDOM_SAMPLE = False  # True = random selection, displayed in frame order
SEED = None  # e.g. 42 for reproducible sampling
SHOW_IMAGES = False  # True to display each image; press any key for next
# =====================================================================


def load_annotations(txt_path, bbox_format="xyxy"):
    """Read first 6 columns from whitespace- or comma-separated TXT."""
    annotations = defaultdict(list)
    with txt_path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            parts = re.split(r"[,\s]+", line.strip()) if line.strip() else []
            if not parts:
                continue
            if len(parts) < 6:
                raise ValueError(f'{txt_path}:{line_no}: expected at least 6 columns, got {len(parts)}')
            frame_id, person_id = (int(float(v)) for v in parts[:2])
            x, y, w, h = map(float, parts[2:6])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError(f"{txt_path}:{line_no}: non-finite coordinates")
            if bbox_format == "xyxy":
                w, h = w - x, h - y
            annotations[frame_id].append((person_id, x, y, w, h))
    return annotations


def get_frame_id(image_path):
    # 00001garden_View2_001004.jpg -> 1004
    match = re.search(r'_(\d+)$', image_path.stem)
    return int(match.group(1)) if match else None


def get_color(person_id):
    # Deterministic BGR color: same ID -> same color across frames/views.
    rng = random.Random(person_id)
    return tuple(rng.randint(60, 255) for _ in range(3))


def draw_boxes(image, objects):
    height, width = image.shape[:2]
    drawn = 0
    for person_id, x, y, w, h in objects:
        if w <= 0 or h <= 0:
            continue
        # Convert (x, y, w, h) to (x1, y1, x2, y2).
        x1, y1 = round(x), round(y)
        x2, y2 = round(x + w), round(y + h)
        # Skip boxes entirely outside the image and clip partial boxes.
        if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
            continue
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = get_color(person_id)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f'ID: {person_id}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(label, font, 0.6, 2)
        tx = min(x1, max(0, width - tw - 6))
        ty = min(height - 1, max(th + 4, y1 - 5))
        cv2.rectangle(image, (tx, ty - th - 4),
                      (min(width - 1, tx + tw + 5), min(height - 1, ty + baseline)),
                      color, -1)
        cv2.putText(image, label, (tx + 2, ty), font, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        drawn += 1
    return drawn


def get_ordered_images(img_dir, sequence_name, test_json=None):
    """Use numeric suffix, not lexicographic order; optionally filter by test JSON."""
    paths = [p for p in img_dir.iterdir()
             if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
             and get_frame_id(p) is not None]
    if test_json is not None:
        with test_json.open('r', encoding='utf-8-sig') as f:
            data = json.load(f)
        wanted = set()
        for record in data['images']:
            parts = record['file_name'].replace(chr(92), '/').split('/')
            if sequence_name in parts[:-1]:
                wanted.add(parts[-1])
        if not wanted:
            raise ValueError(f'No images for {sequence_name} in {test_json}')
        missing = wanted - {p.name for p in paths}
        if missing:
            raise FileNotFoundError(f'{len(missing)} selected images missing; first: {sorted(missing)[0]}')
        paths = [p for p in paths if p.name in wanted]
    paths.sort(key=lambda p: (get_frame_id(p), p.name))
    if not paths:
        raise ValueError(f'No numbered images in {img_dir}')
    if len({get_frame_id(p) for p in paths}) != len(paths):
        raise ValueError(f'Duplicate frame numbers in {img_dir}')
    return paths


def process_sequence(sequence_dir, output_dir, count, rng, show, annotation=None,
                     bbox_format="xyxy", max_frame=None, frame_mode="index",
                     test_json=None, random_sample=False):
    match = re.search(r'_(View\d+)$', sequence_dir.name, re.IGNORECASE)
    if not match:
        raise ValueError(f'Cannot identify View1/View2 from {sequence_dir.name}')
    view = match.group(1)
    img_dir = sequence_dir / 'img1'
    txt_path = annotation or (sequence_dir / 'gt' / f'{view}.txt')
    if not img_dir.is_dir():
        raise FileNotFoundError(img_dir)
    if not txt_path.is_file():
        raise FileNotFoundError(txt_path)
    annotations = load_annotations(txt_path, bbox_format)
    paths = get_ordered_images(img_dir, sequence_dir.name, test_json)

    # Enumerate ALL selected images before filtering by annotations. A frame
    # with zero detections must not shift the mapping of subsequent frames.
    pairs = [(p, i if frame_mode == 'index' else get_frame_id(p))
             for i, p in enumerate(paths, 1)]
    available = {fid for _, fid in pairs}
    unmatched = sorted(set(annotations) - available)
    if unmatched:
        print(f'  WARNING: {len(unmatched)} TXT frames have no image; first: {unmatched[:5]}')
    if frame_mode == 'index' and test_json is None and annotations and max(annotations) < len(paths):
        print('  NOTE: More images than last predicted frame. This can be normal if')
        print('  trailing frames have no detections. If img1 has extra untested images, use --test-json.')
    candidates = [(p, fid) for p, fid in pairs
                  if fid in annotations and (max_frame is None or fid <= max_frame)]
    if random_sample and count and len(candidates) > count:
        candidates = sorted(rng.sample(candidates, count), key=lambda item: item[1])
    limit = count or len(candidates)
    dest = output_dir / sequence_dir.name
    dest.mkdir(parents=True, exist_ok=True)
    print(f'\n[{sequence_dir.name}] {len(paths)} images; {len(candidates)} annotated; labels: {txt_path.name}')
    print(f'  Mapping: TXT {pairs[0][1]} -> {paths[0].name}; TXT {pairs[-1][1]} -> {paths[-1].name}')
    saved = 0
    for path, frame_id in candidates:
        if saved >= limit:
            break
        image = cv2.imread(str(path))
        if image is None:
            print(f'  WARNING: cannot read {path.name}')
            continue
        n = draw_boxes(image, annotations[frame_id])
        if not n:
            print(f'  WARNING: no valid boxes in {path.name}')
            continue
        out_path = dest / f'{path.stem}_bbox.jpg'
        if not cv2.imwrite(str(out_path), image):
            raise OSError(f'Cannot save {out_path}')
        saved += 1
        print(f'  {saved}/{limit}: TXT frame {frame_id} -> {path.name} | {n} boxes')
        if show:
            preview = image
            h, w = image.shape[:2]
            scale = min(1.0, 1280 / w, 800 / h)
            if scale < 1:
                preview = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
            cv2.imshow('Bounding boxes - press any key for next', preview)
            cv2.waitKey(0)
    if saved < limit:
        print(f'  WARNING: saved only {saved}/{limit} valid images.')
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT_PATH, help='Sequence folder, img1 folder, or test/train parent folder')
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--annotation', type=Path, help='Explicit prediction or ground-truth TXT file')
    parser.add_argument('--bbox-format', choices=['xywh', 'xyxy'], default=BBOX_FORMAT, help='Coordinate convention in TXT (default: xyxy)')
    parser.add_argument('--max-frame', type=int, help='Maximum TXT frame number')
    parser.add_argument('--frame-mode', choices=['index', 'filename'], default=FRAME_MODE)
    parser.add_argument('--test-json', type=Path, default=TEST_JSON, help='Restrict images to those selected for inference')
    parser.add_argument('--random', action='store_true', default=RANDOM_SAMPLE, help='Randomly sample frames instead of taking the first ones')
    parser.add_argument('--count', type=int, default=NUM_IMAGES)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--show', action='store_true', default=SHOW_IMAGES)
    args = parser.parse_args()
    if args.count < 0:
        parser.error('--count must be nonnegative (0 means all)')
    root = args.input.expanduser()
    if root.name.lower() == 'img1':
        root = root.parent
    if not root.is_dir():
        parser.error(f'Folder does not exist: {root}')
    if (root / 'img1').is_dir():
        sequences = [root]
    else:
        sequences = sorted(p for p in root.iterdir() if p.is_dir() and (p / 'img1').is_dir())
    if not sequences:
        parser.error(f'No sequence containing img1 found in {root}')
    if args.annotation and len(sequences) != 1:
        parser.error("--annotation requires a single sequence folder")
    rng = random.Random(args.seed)
    total = 0
    errors = 0
    try:
        for sequence in sequences:
            try:
                total += process_sequence(sequence, args.output, args.count, rng, args.show, args.annotation, args.bbox_format, args.max_frame, args.frame_mode, args.test_json, args.random)
            except (OSError, ValueError) as exc:
                errors += 1
                print(f'  ERROR [{sequence.name}]: {exc}')
        print(f'\nDone: {total} images saved to {args.output.resolve()}')
    finally:
        if args.show:
            cv2.destroyAllWindows()
    return 1 if errors or total == 0 else 0


if __name__ == '__main__':
    raise SystemExit(main())
