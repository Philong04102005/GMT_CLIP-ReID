from collections import deque
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision import transforms


class ClipReIDEncoder:
    """Load the visual encoder from a person ViT-CLIP-ReID checkpoint."""

    def __init__(self, weights, batch_size, input_format):
        if not weights or not Path(weights).is_file():
            raise FileNotFoundError(f"Set VIDEO_TEST.CLIP_REID.WEIGHTS to a checkpoint file (got {weights!r})")
        if batch_size < 1:
            raise ValueError("VIDEO_TEST.CLIP_REID.BATCH_SIZE must be positive")
        if input_format not in {"RGB", "BGR"}:
            raise ValueError("CLIP-ReID requires INPUT.FORMAT RGB or BGR")

        # Import the sibling repository's vision code without loading CLIP's text tokenizer.
        source = Path(__file__).resolve().parents[3] / "CLIP-ReID" / "model" / "clip" / "model.py"
        if not source.is_file():
            raise FileNotFoundError(f"CLIP-ReID source is missing: {source}")
        spec = spec_from_file_location("clip_reid_vision", source)
        vision = module_from_spec(spec)
        spec.loader.exec_module(vision)

        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
        if "cv_embed" in state:
            raise ValueError("Use the ViT-CLIP-ReID person checkpoint without SIE/OLP")
        prefix = "image_encoder."
        image_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        self.visual = vision.VisionTransformer(
            h_resolution=16, w_resolution=8, patch_size=16, stride_size=16,
            width=768, layers=12, heads=12, output_dim=512,
        ).eval().requires_grad_(False)
        try:
            self.visual.load_state_dict(image_state)
        except RuntimeError as exc:
            raise ValueError("Expected a ViT-CLIP-ReID person checkpoint with 256x128 input and stride 16") from exc

        self.batch_size = batch_size
        self.input_format = input_format
        self.preprocess = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    @torch.no_grad()
    def __call__(self, image, boxes):
        features = boxes.new_zeros((len(boxes), 1280), dtype=torch.float32)
        if len(boxes) == 0:
            return features

        device = boxes.device
        if self.visual.conv1.weight.device != device:
            self.visual.to(device)
        pixels = image.detach().to(device="cpu", dtype=torch.uint8)
        if self.input_format == "BGR":
            pixels = pixels.flip(0)
        frame = Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())
        boxes = boxes.detach().cpu()
        valid = boxes.isfinite().all(dim=1) & (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        valid_rows = valid.nonzero(as_tuple=True)[0].tolist()
        crop_boxes = torch.cat((boxes[:, :2].floor(), boxes[:, 2:].ceil()), dim=1).tolist()

        for start in range(0, len(valid_rows), self.batch_size):
            images, rows = [], []
            for row in valid_rows[start:start + self.batch_size]:
                x1, y1, x2, y2 = crop_boxes[row]
                left, top = max(0, int(x1)), max(0, int(y1))
                right, bottom = min(frame.width, int(x2)), min(frame.height, int(y2))
                if right > left and bottom > top:
                    images.append(self.preprocess(frame.crop((left, top, right, bottom))))
                    rows.append(row)
            if images:
                _, spatial, projected = self.visual(torch.stack(images).to(device))
                # Match CLIP-ReID's inference with TEST.NECK_FEAT set to 'before'.
                embedding = torch.cat((spatial[:, 0], projected[:, 0]), dim=1).float()
                features[rows] = F.normalize(embedding, dim=1)
        return features


class ClipTrackMatcher:
    """Assign IDs within GMT's tracking window, then search inactive tracks."""

    def __init__(self, active_threshold, memory_threshold, bank_size):
        if not 0 < active_threshold <= 1 or not 0 < memory_threshold <= 1:
            raise ValueError("CLIP-ReID cosine thresholds must be in (0, 1]")
        self.active_threshold = active_threshold
        self.memory_threshold = memory_threshold
        self.bank_size = bank_size
        self.bank = {}
        self.last_id = 0

    @staticmethod
    def _match(query, candidates, threshold):
        similarity = (query @ candidates.T).cpu()
        valid = similarity.isfinite() & (similarity >= threshold)
        # Make a rejected pair cost more than all accepted pairs combined.
        cost = (1 - similarity).masked_fill(~valid, len(query) + 1)
        rows, cols = linear_sum_assignment(cost.numpy())
        accepted = valid[rows, cols].numpy()
        return rows[accepted], cols[accepted]

    def assign(self, detections, history):
        query = detections.reid_features
        assigned = torch.full((len(query),), -1, dtype=torch.long, device=query.device)
        if len(query) == 0:
            return assigned

        active_ids = assigned[:0]
        if history:
            ids = torch.cat([inst.track_ids for inst in history])
            features = torch.cat([inst.reid_features for inst in history])
            active_ids, inverse = ids.unique(return_inverse=True)
            prototypes = features.new_zeros((len(active_ids), features.shape[1]))
            prototypes.index_add_(0, inverse, features)
            rows, cols = self._match(query, F.normalize(prototypes, dim=1), self.active_threshold)
            assigned[rows] = active_ids[cols]

        unmatched = (assigned < 0).nonzero(as_tuple=True)[0]
        if self.bank and len(unmatched):
            active = set(active_ids.tolist())
            inactive = [track_id for track_id, samples in self.bank.items()
                        if track_id not in active and len(samples) == self.bank_size]
            if inactive:
                prototypes = torch.stack([torch.stack(list(self.bank[track_id])).sum(dim=0)
                                          for track_id in inactive])
                rows, cols = self._match(query[unmatched], F.normalize(prototypes, dim=1), self.memory_threshold)
                assigned[unmatched[rows]] = assigned.new_tensor(inactive)[cols]

        needs_id = assigned < 0
        count = int(needs_id.sum())
        assigned[needs_id] = torch.arange(self.last_id + 1, self.last_id + count + 1, device=query.device)
        self.last_id += count

        if self.bank_size > 0:
            valid_rows = query.norm(dim=1).gt(0).nonzero(as_tuple=True)[0].tolist()
            for row, track_id in zip(valid_rows, assigned[valid_rows].tolist()):
                if track_id not in self.bank:
                    self.bank[track_id] = deque(maxlen=self.bank_size)
                self.bank[track_id].append(query[row].clone())
        return assigned
