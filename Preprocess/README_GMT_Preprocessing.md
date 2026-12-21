# GMT — Data Preprocessing Pipeline

> **Capstone Project | Multi-Camera Multi-Target Tracking (MC-MTT)**  
> Dataset đang sử dụng: VisionTrack — test split  
> Phạm vi: từ dữ liệu thô đến đầu vào mô hình; không thực hiện huấn luyện hay benchmark trong tài liệu này.

## 1. Mục tiêu và tiến độ

Tài liệu mô tả vai trò các file trong GMT (*Effective Global Framework for Multi-Camera Multi-Target Tracking*), thứ tự gọi các thành phần, định dạng dữ liệu và cách kiểm tra preprocessing độc lập với quá trình học.

| Công việc | Trạng thái hiện tại |
|---|---|
| WSL2, Ubuntu 22.04, Python 3.10 | Đã thiết lập |
| CUDA Toolkit 11.8, PyTorch 2.0.0 + cu118 | Đã thiết lập |
| Detectron2, VS Code WSL, môi trường `gmt` | Đã thiết lập |
| VisionTrack test | Đã tải |
| Chuyển đổi annotation bằng `creat_json.py` | Đã tạo `test.json` (~103 MB theo terminal) |
| Kiểm tra JSON và đường dẫn ảnh | Cần kiểm tra |
| Thống kê và trực quan hóa dữ liệu | Cần thực hiện |
| Kiểm tra DataLoader và DatasetMapper | Cần thực hiện |
| Training Stage 1 / Stage 2 | Chưa thực hiện, không thuộc phạm vi hiện tại |
| Inference và benchmark | Chưa thực hiện |

**Phạm vi kết quả:** Hiện chỉ có tập test, nên thống kê thực nghiệm chỉ đại diện cho tập test, không phải toàn bộ VisionTrack. Những nội dung liên quan đến training bên dưới là phân tích source code, chưa phải kết quả chạy thực tế.

## 2. Luồng tổng thể

```mermaid
flowchart TD
    A[Raw dataset: images + gt.txt] --> B[creat_json.py]
    B --> C[COCO-like JSON: images, annotations, videos, categories]
    C --> D[mot.py: DatasetCatalog]
    D --> E[gtr_dataset_dataloader.py: group by video_id]
    E --> F[Sampler + MapDataset]
    F --> G[gtr_dataset_mapper.py]
    H[custom_build_augmentation.py] --> G
    I[custom_augmentation_impl.py] --> J[custom_transform.py]
    H --> I
    J --> G
    K[custom_dataset_mapper.py: transform labels] --> G
    G --> L[DataLoader yields list of frame dictionaries]
    L --> M[train_net.py: model data]
    M --> N[gtr_rcnn.py: preprocess_image]
    N --> O[ImageList tensor + ground-truth Instances]
    O --> P[Backbone / detection / association / losses]
    Q[config.py + YAML] -. configuration .-> E
    Q -. configuration .-> G
    Q -. configuration .-> N
```

Đọc sơ đồ theo chiều dữ liệu. Augmentation không phải một bước tách rời sau mapper: mapper gọi các phép biến đổi trong khi xử lý mỗi mẫu. DataLoader kết hợp sampler, mapper và collator để trả dữ liệu cho vòng lặp training.

| Giai đoạn | Đầu vào | Đầu ra |
|---|---|---|
| Offline preprocessing | Ảnh và GT gốc | JSON annotation |
| Dataset registration | JSON và thư mục ảnh | Danh sách record |
| Grouping / sampling | Record từng ảnh | Mẫu video/scene nhiều camera |
| Online preprocessing | Mẫu video | Ảnh CHW tensor, nhãn Instances (training) |
| Model input preparation | Danh sách record đã map | ImageList tensor, nhãn trên thiết bị model |
| Model learning | Tensor và nhãn | Feature, dự đoán, loss |

## 3. Bản đồ source code

Các đường dẫn dưới đây tính từ thư mục gốc GMT. Danh sách được đối chiếu với repository công khai [FoxCanned/GMT](https://github.com/FoxCanned/GMT), nhánh `main`; phiên bản cục bộ có thể khác.

```text
GMT/
├── creat_json.py                            # Chuyển đổi dữ liệu gốc
├── dataset/                                 # Tên thư mục trên máy hiện tại
│   └── VisionTrack/
│       ├── test/                            # Ảnh và ground truth
│       └── annotations/
│           └── test.json                    # Đầu ra đã tạo
├── configs/
│   ├── Base-CenterNet.yaml
│   ├── VISION_stage1.yaml
│   ├── VISION_stage2.yaml
│   └── VISION_test.yaml
├── gtr/
│   ├── config.py
│   ├── data/
│   │   ├── datasets/
│   │   │   └── mot.py
│   │   ├── gtr_dataset_dataloader.py
│   │   ├── custom_dataset_dataloader.py
│   │   ├── gtr_dataset_mapper.py
│   │   ├── custom_dataset_mapper.py
│   │   ├── custom_build_augmentation.py
│   │   └── transforms/
│   │       ├── custom_augmentation_impl.py
│   │       └── custom_transform.py
│   └── modeling/
│       └── meta_arch/
│           ├── gtr_rcnn.py
│           └── custom_rcnn.py                # Có trên main; kiểm tra bản local
├── train_net.py
└── test_net.py
```

`custom_transform.py` và `custom_rcnn.py` là hai file khác nhau. File đầu nằm trong `gtr/data/transforms/`, thuộc tiền xử lý ảnh. File sau nằm trong `gtr/modeling/meta_arch/` của repository công khai, thuộc kiến trúc mô hình. Nếu chỉ phân tích preprocessing, không cần đọc sâu `custom_rcnn.py`.

Kiểm tra danh sách thực tế trên máy (không cần pull lại):

```bash
find gtr/data -type f -name '*.py' | sort
find gtr/modeling/meta_arch -type f -name '*.py' | sort
find . -name 'custom_rcnn.py'
git rev-parse --short HEAD  # nếu thư mục được clone bằng git
```

## 4. Offline preprocessing — `creat_json.py`

### 4.1. Đầu vào và đầu ra

Mỗi sequence trong tập dữ liệu cần có cấu trúc phù hợp với script:

```text
VisionTrack/
└── test/
    └── <scene>_<view>/
        ├── img1/
        │   ├── 000001.jpg
        │   └── ...
        └── gt/
            └── gt.txt
```

Tên sequence và file ảnh trên là minh họa; phải giữ quy ước thực tế của dataset. Script tách scene từ phần đầu tên sequence và lấy số camera từ ký tự cuối phần view. Không tự đổi tên mà chưa kiểm tra quy ước này.

Các trường GT mà script sử dụng gồm frame, tracking ID, bốn giá trị bbox dạng XYWH và confidence. Script không tạo ảnh mới: nó đọc ảnh để lấy kích thước và ghi thông tin cùng nhãn vào JSON. Nếu `gt.txt` không tồn tại, ảnh vẫn có thể được ghi nhưng không có nhãn tương ứng.

### 4.2. Cấu hình và chạy

Trong CMD Windows:

```cmd
wsl -d Ubuntu-22.04
```

Trong WSL:

```bash
source ~/venvs/gmt/bin/activate
cd /mnt/c/Users/longnpp/Documents/Work/School/CapstoneProject/GMT
code .
find dataset -name test.json
```

Trong `creat_json.py`, cấu hình phù hợp với trường hợp không có thư mục `images/` trung gian:

```python
DATA_PATH = './dataset/VisionTrack/'
OUT_PATH = DATA_PATH + 'annotations/'
SPLITS = ['test']
SAVE_JSON = True
```

Nếu cấu trúc thực tế có `VisionTrack/images/test`, hãy đặt `DATA_PATH` thành `./dataset/VisionTrack/images/`. Sử dụng kết quả `find` để xác định vị trí đúng. Không chạy lại nếu JSON hiện có đầy đủ và không cần thay đổi dữ liệu.

```bash
python -u creat_json.py
ls -lh dataset/VisionTrack/annotations/
```

### 4.3. Schema đầu ra

| Nhóm | Trường | Ý nghĩa |
|---|---|---|
| images | `id`, `file_name` | ID ảnh và đường dẫn tương đối |
| images | `height`, `width` | Độ phân giải gốc |
| images | `video_id`, `view_id`, `frame_id` | Scene/video, camera, thứ tự frame trong camera |
| images | `prev_image_id`, `next_image_id` | Liên kết ảnh liền kề trong sequence; -1 ở biên |
| annotations | `id`, `image_id`, `category_id` | ID nhãn, ảnh liên kết, lớp đối tượng |
| annotations | `instance_id`, `view_id` | ID người và camera |
| annotations | `bbox`, `area`, `conf`, `iscrowd` | Hộp XYWH, diện tích và metadata |
| videos | `id`, `file_name`, `view_num` | Metadata scene và số view theo quy ước converter |
| categories | `id`, `name` | Lớp person |

`train_stage1.json` và `train.json` dùng cùng ảnh train. Converter cộng offset theo scene cho `train_stage1` và giữ ID gốc cho `train` / `test`. Cần xác minh quy ước ID và tính duy nhất trước khi dùng các ID này để thống kê toàn dataset.

## 5. Dataset registration — `gtr/data/datasets/mot.py`

Các entry point cần đọc: `register_mot_instances()` và `load_video_divo_json()`.

File này liên kết tên dataset trong YAML với thư mục ảnh và annotation, đọc JSON bằng COCO API, gắn nhãn cho từng record, chuẩn hóa chỉ số category và xử lý instance ID theo cấu hình loader. Bbox được đánh dấu là `XYWH_ABS`.

| Tên đăng ký | Split |
|---|---|
| `VISION_stage1` | train_stage1.json |
| `VISION_train` | train.json |
| `VISION_test` | test.json |

Code gốc dùng prefix `datasets/` và đường dẫn `VisionTrack/images/...`. Máy hiện tại dùng `dataset/` (không có s). Kiểm tra trước khi chỉnh:

```bash
grep -nE 'VISION_test|VISION_train|VISION_stage1|os.path.join' gtr/data/datasets/mot.py
find dataset -name test.json
```

Nếu cấu trúc local là `dataset/VisionTrack/test/`, entry test cần tương ứng:

```python
'VISION_test': ('VisionTrack/test/', 'VisionTrack/annotations/test.json'),
```

Đổi prefix đăng ký từ `datasets` sang `dataset` nếu đang sử dụng trực tiếp đường dẫn local. Nếu các đường dẫn đã đúng thì giữ nguyên. Trường hợp thư mục `images/` tồn tại, giữ `images/` trong cả hai đường dẫn. Không cần sửa các split train chưa sử dụng ngay.

## 6. Data loading và sampling

| File | Thành phần cần đọc | Vai trò |
|---|---|---|
| `gtr/data/gtr_dataset_dataloader.py` | `get_DIVO_video_dataset_dicts`, `build_gtr_train_loader`, `build_gtr_test_loader` | Gom record theo video_id, xây dựng dataset, sampler, DataLoader |
| `gtr/data/custom_dataset_dataloader.py` | `MultiDatasetSampler`, `build_custom_train_loader` | Lấy mẫu theo nguồn dataset và hỗ trợ pipeline không dùng video |

Với pipeline video, các record cùng video được gom vào mẫu có dạng `video_id`, `images`, `dataset_source`, `view_num`. `DatasetFromList` lưu các mẫu; `MapDataset` gọi mapper khi lấy mẫu. Sampler quyết định video nào được chọn, còn mapper quyết định cách lấy frame trong video.

**Lưu ý single GPU:** `build_gtr_train_loader()` của main có điều kiện `batch_size == 1`, với `batch_size = IMS_PER_BATCH // world_size`. Hai config VisionTrack train đặt `IMS_PER_BATCH: 2`. Nếu sau này thử loader training với một GPU, có thể cần override `SOLVER.IMS_PER_BATCH` thành 1. Đây là vấn đề cấu hình loader, không phải lỗi CUDA.

## 7. Online preprocessing — DatasetMapper và augmentation

### 7.1. `gtr/data/gtr_dataset_mapper.py`

Đây là file chính để nghiên cứu cách xử lý mẫu video trước khi đưa vào model. Trong `train_net.py`, lựa chọn mapper phụ thuộc `REID`, `MULTI_MODAL`, `VIDEO_INPUT`:

| Điều kiện | Mapper |
|---|---|
| REID, không MULTI_MODAL | REIDDatasetMapper |
| MULTI_MODAL, không REID | VISIONTDatasetMapper |
| MULTI_MODAL và REID | VISIONTREIDDatasetMapper |
| Không hai chế độ trên, VIDEO_INPUT | DIVODatasetMapper |
| Không VIDEO_INPUT | CustomDatasetMapper |

VisionTrack Stage 1 sử dụng REIDDatasetMapper; Stage 2 sử dụng DIVODatasetMapper theo các config công khai. Các mapper có nhánh xử lý dữ liệu video, lấy mẫu frame, đọc ảnh, áp dụng biến đổi và tạo tensor. Không nên suy ra chính xác số frame tổng cộng từ `TRAIN_LEN` mà bỏ qua số view và nhánh lấy mẫu thực tế.

### 7.2. Các file biến đổi dữ liệu

| File | Hàm/class chính | Nhiệm vụ |
|---|---|---|
| `custom_build_augmentation.py` | `build_custom_augmentation` | Chọn resize/crop theo config; thêm RandomFlip trong training |
| `transforms/custom_augmentation_impl.py` | `EfficientDetResizeCrop` | Tính scale và offset crop |
| `transforms/custom_transform.py` | `EfficientDetResizeCropTransform` | Áp dụng resize/crop lên ảnh và tọa độ |
| `custom_dataset_mapper.py` | `custom_transform_instance_annotations` | Chuyển đổi bbox, cập nhật nhãn theo transform và xử lý clipping theo cấu hình |
| `gtr_dataset_mapper.py` | `custom_annotations_to_instances` | Tạo Detectron2 Instances: gt_boxes, gt_classes, gt_instance_ids |

Các file trong bảng thuộc `gtr/data/`. Phép biến đổi phải áp dụng nhất quán lên ảnh và tọa độ nhãn; chuyển đổi từ XYWH sang XYXY diễn ra ở pipeline nhãn. Với `NOT_CLAMP_BOX: True`, không nên mặc định rằng mọi bbox được clip về biên ảnh.

### 7.3. Định dạng đầu vào sau mapper

Ví dụ minh họa một record sau mapping trong training:

```text
{
  image: Tensor[C,H,W],
  file_name: path,
  height: original_height,
  width: original_width,
  view_id: camera_id,
  video_id: scene_id,
  instances: Instances(
    gt_boxes: Tensor[N,4],       # XYXY
    gt_classes: Tensor[N],
    gt_instance_ids: Tensor[N]
  )
}
```

`N` là số instance còn lại sau xử lý. Danh sách record được trả về cho vòng lặp model, không nhất thiết là một tensor video 5 chiều. Khi inference, không giả định rằng ground-truth Instances luôn được tạo giống training.

## 8. Tham số preprocessing trong config

Nguồn: `gtr/config.py`, `configs/Base-CenterNet.yaml`, `configs/VISION_stage1.yaml`, `configs/VISION_stage2.yaml`, `configs/VISION_test.yaml`.

| Tham số trong YAML công khai | Stage 1 | Stage 2 |
|---|---:|---:|
| INPUT.FORMAT | RGB | RGB |
| INPUT.CUSTOM_AUG | EfficientDetResizeCrop | EfficientDetResizeCrop |
| INPUT.TRAIN_SIZE | 1280 | 1280 |
| INPUT.VIDEO.TRAIN_LEN | 10 | 9 |
| INPUT.VIDEO.SAMPLE_RANGE | 10.0 | 10.0 |
| INPUT.SCALE_RANGE | 0.8–1.2 | 0.8–1.2 |
| INPUT.NOT_CLAMP_BOX | True | True |
| INPUT.TEST_SIZE | 1560 | 1560 |
| INPUT.VIDEO.TEST_LEN | 32 | 32 |
| SOLVER.IMS_PER_BATCH | 2 | 2 |
| DATASETS.TRAIN | VISION_stage1 | VISION_train |
| VIDEO_INPUT | True | True |
| REID | True | False (default) |

Kích thước target không có nghĩa mọi ảnh sau resize/crop đều là 1280 × 1280. Padding và ghép tensor được xử lý ở bước đầu vào model. Test sử dụng cấu hình riêng và không có random flip của training trong augmentation builder.

## 9. Ranh giới với quá trình học

`train_net.py` xây dựng mapper và loader, sau đó nhận `data` trong vòng lặp training và gọi `model(data)`. Bên trong `GTRRCNN.forward()` (`gtr/modeling/meta_arch/gtr_rcnn.py`), nhánh training gọi `preprocess_image()` trước khi gọi backbone; ground truth được chuyển sang thiết bị model.

`CustomRCNN` (trong `custom_rcnn.py` của main) kế thừa `GeneralizedRCNN` từ Detectron2. Chuẩn hóa pixel và padding của `preprocess_image()` thuộc tầng kiến trúc Detectron2; không phải chức năng của `custom_transform.py`. Có thể tìm chính xác nơi cài đặt trên môi trường local:

```bash
python - <<'PY'
import inspect
from detectron2.modeling.meta_arch.rcnn import GeneralizedRCNN
print(inspect.getfile(GeneralizedRCNN))
print(inspect.getsource(GeneralizedRCNN.preprocess_image))
PY
```

Từ backbone trở đi là phần model. Training mới yêu cầu tính loss, backward và optimizer step. `test_net.py` là nhánh inference/evaluation, không phải training.

## 10. Kiểm tra và thống kê tập test hiện có

Đoạn script dưới đây là **công cụ bổ sung đề xuất cho Capstone**, không phải file gốc của tác giả. Chỉ sử dụng thư viện chuẩn Python; không cần GPU, checkpoint, Detectron2 hay TAO. Nó đọc JSON, kiểm tra file ảnh có tồn tại, kiểm tra ID và tạo báo cáo JSON. Kiểm tra sự tồn tại file không đồng nghĩa với kiểm tra ảnh giải mã được.

Tạo file `preprocessing_summary.py` trong GMT và dán nội dung sau:

```python
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--json', required=True, type=Path)
p.add_argument('--images', required=True, type=Path)
p.add_argument('--output', type=Path, default=Path('preprocessing_summary.json'))
args = p.parse_args()

data = json.loads(args.json.read_text(encoding='utf-8'))
images = data['images']
anns = data['annotations']
by_id = {im['id']: im for im in images}
views = Counter((im['video_id'], im['view_id']) for im in images)
res = Counter((im['width'], im['height']) for im in images)
identity_views = defaultdict(set)
ann_by_scene_view = Counter()
missing_files = sum(not (args.images / im['file_name']).is_file() for im in images)
orphans = invalid_bbox = unknown_ids = 0
for a in anns:
    im = by_id.get(a['image_id'])
    if im is None:
        orphans += 1
        continue
    scene, view = im['video_id'], im['view_id']
    ann_by_scene_view[(scene, view)] += 1
    pid = a.get('instance_id')
    if pid is None or pid <= 0:
        unknown_ids += 1
    else:
        identity_views[(scene, pid)].add(view)
    b = a.get('bbox', [])
    if (len(b) != 4 or not all(math.isfinite(v) for v in b)
            or b[2] <= 0 or b[3] <= 0):
        invalid_bbox += 1

report = {
    'split': 'test',
    'images': len(images),
    'annotations': len(anns),
    'scenes': len({im['video_id'] for im in images}),
    'scene_camera_pairs': len(views),
    'identity_scene_pairs_positive_ids': len(identity_views),
    'cross_camera_identity_scene_pairs': sum(len(v) > 1 for v in identity_views.values()),
    'annotations_with_nonpositive_or_missing_id': unknown_ids,
    'missing_image_files': missing_files,
    'duplicate_image_ids': len(images) - len(by_id),
    'duplicate_annotation_ids': len(anns) - len({a['id'] for a in anns}),
    'orphan_annotations': orphans,
    'invalid_bbox_non_orphan': invalid_bbox,
    'missing_ids_range': sum('ids_range' not in im for im in images),
    'missing_len_seq': sum('len_seq' not in im for im in images),
    'resolutions': [{'width': w, 'height': h, 'count': n}
                    for (w, h), n in sorted(res.items())],
    'per_scene_camera': [
        {'scene': s, 'camera': v, 'images': n,
         'annotations': ann_by_scene_view[(s, v)]}
        for (s, v), n in sorted(views.items())
    ],
}
args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
print('Saved:', args.output)
```

Chạy trong thư mục GMT (điều chỉnh nếu `find` cho thấy có thư mục `images/`):

```bash
python preprocessing_summary.py \
  --json dataset/VisionTrack/annotations/test.json \
  --images dataset/VisionTrack/test \
  --output preprocessing_summary.json
```

Các chỉ số identity được đếm theo cặp `(video_id, instance_id)`, không gộp ID giống nhau giữa các scene. Thống kê cross-camera chỉ có ý nghĩa nếu GT dùng ID nhất quán giữa camera trong cùng scene. Camera ở đây là cặp scene-camera, không nhất thiết là số camera vật lý duy nhất. Script không tự sửa dữ liệu hay chứng minh ảnh và nhãn hoàn toàn hợp lệ.

## 11. Vấn đề tương thích cần kiểm tra trước khi chạy loader

Trong phiên bản main đã kiểm tra, `load_video_divo_json()` đọc trực tiếp `ids_range` và `len_seq` từ mỗi image record. `creat_json.py` hiện không xuất hai trường này. Đây là khả năng gây `KeyError` khi đọc JSON tự tạo, dù file đã tồn tại và có kích thước 103 MB.

```bash
grep -nE 'ids_range|len_seq' creat_json.py gtr/data/datasets/mot.py gtr/data/gtr_dataset_mapper.py
```

Dùng thống kê ở mục 10 để biết có bao nhiêu record thiếu trường. Không tự điền 0 hoặc số liệu tùy ý: cần xác minh định nghĩa các trường trong mapper, commit cục bộ và annotation chính thức trước khi bổ sung. Có thể kiểm tra ảnh mẫu, sự khớp frame giữa các camera, cách suy ra `view_num` và các bbox ngoài biên. Chưa khẳng định dataloader đã chạy thành công trên máy hiện tại.

Lỗi `ModuleNotFoundError: No module named 'tao.toolkit'` phát sinh khi import module evaluation qua `test_net.py`. Không cần xử lý lỗi này để chạy converter hoặc script thống kê độc lập. `CH_FPN_1x.pth` cũng không cần cho preprocessing; checkpoint tracking phù hợp chỉ cần khi thực hiện inference/benchmark.

## 12. Checklist báo cáo Capstone

- [x] Chuẩn bị test dataset và tạo JSON.
- [ ] Kiểm tra số ảnh, annotation, scene và cặp scene-camera.
- [ ] Kiểm tra đường dẫn, ID, trường metadata còn thiếu và bbox bất hợp lệ.
- [ ] Kiểm tra một số ảnh có giải mã được và bbox khớp hình ảnh.
- [ ] Vẽ biểu đồ số ảnh/annotation theo camera và scene.
- [ ] Trực quan hóa bbox và cùng identity trên các camera (nếu GT hỗ trợ).
- [ ] Mô tả offline và online preprocessing theo source code.
- [ ] Kiểm tra riêng mapper/loader trên mẫu phù hợp, không gọi model nếu chưa cần.
- [ ] Phân biệt kết quả quan sát trên test với cấu hình training của tác giả.

**Thứ tự ưu tiên đọc code:** `creat_json.py` → `mot.py` → `gtr_dataset_dataloader.py` → `gtr_dataset_mapper.py` → augmentation/transform → YAML → điểm gọi `model(data)` trong `train_net.py`. Chỉ đọc phần đầu của `gtr_rcnn.py` liên quan input nếu phạm vi kết thúc trước backbone.

## 13. Nguồn tham chiếu

Repository công khai: https://github.com/FoxCanned/GMT — nhánh `main`, đối chiếu ngày 12/12/2026.

- [Converter](https://github.com/FoxCanned/GMT/blob/main/creat_json.py)
- [Dataset registration](https://github.com/FoxCanned/GMT/blob/main/gtr/data/datasets/mot.py)
- [Video DataLoader](https://github.com/FoxCanned/GMT/blob/main/gtr/data/gtr_dataset_dataloader.py)
- [Custom DataLoader](https://github.com/FoxCanned/GMT/blob/main/gtr/data/custom_dataset_dataloader.py)
- [Video mapper](https://github.com/FoxCanned/GMT/blob/main/gtr/data/gtr_dataset_mapper.py)
- [Custom mapper](https://github.com/FoxCanned/GMT/blob/main/gtr/data/custom_dataset_mapper.py)
- [Augmentation builder](https://github.com/FoxCanned/GMT/blob/main/gtr/data/custom_build_augmentation.py)
- [Augmentation implementation](https://github.com/FoxCanned/GMT/blob/main/gtr/data/transforms/custom_augmentation_impl.py)
- [Transform implementation](https://github.com/FoxCanned/GMT/blob/main/gtr/data/transforms/custom_transform.py)
- [GTR config](https://github.com/FoxCanned/GMT/blob/main/gtr/config.py)
- [VisionTrack Stage 1](https://github.com/FoxCanned/GMT/blob/main/configs/VISION_stage1.yaml) và [Stage 2](https://github.com/FoxCanned/GMT/blob/main/configs/VISION_stage2.yaml)
- [Training entry point](https://github.com/FoxCanned/GMT/blob/main/train_net.py)
- [GTRRCNN](https://github.com/FoxCanned/GMT/blob/main/gtr/modeling/meta_arch/gtr_rcnn.py), [CustomRCNN](https://github.com/FoxCanned/GMT/blob/main/gtr/modeling/meta_arch/custom_rcnn.py)

**Giới hạn:** Tài liệu được tổng hợp từ source công khai và thông tin tiến độ bạn đã cung cấp, không truy cập trực tiếp project hay JSON trên máy bạn. Các số liệu ngoài kích thước JSON được báo cáo chưa được xác nhận. Script thống kê là phần bổ sung, chưa chạy trên dataset thực tế của bạn. Nên lưu tài liệu dưới tên `README_GMT_Preprocessing.md` để không ghi đè README gốc của tác giả.
