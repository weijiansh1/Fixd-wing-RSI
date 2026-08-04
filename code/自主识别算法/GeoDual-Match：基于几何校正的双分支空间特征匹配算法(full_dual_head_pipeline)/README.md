# 主视觉到最佳双头匹配：完整运行接口

本目录把固定翼飞行拍摄图片完整接到冻结的最佳双头空间匹配器。正式接口只从 `Image/` 读取图片，运行时不训练、不读取真值，也不需要原始 58 张模板 PNG；模板嵌入和离线权重已经保存在 `.npz` 中。

## 固定目录

```text
full_dual_head_pipeline/
├── Image/                    飞行过程拍摄的原图
│   ├── 01.jpg                第 1 秒
│   ├── 02.jpg                第 2 秒
│   └── 100.jpg               第 100 秒，不截断
├── selected_images.txt       本次需要进入 Pipeline 的图片编号
├── Output/                   程序自动创建的批次结果
├── run_image_pipeline.py     推荐的唯一批量入口
├── image_pipeline_api.py     相机或上位机 Python 接口
├── run_pipeline.py           单张调试入口
└── pipeline_api.py           单张底层 API
```

`Image/` 顶层只接受 `.jpg/.jpeg/.png`。文件名必须是拍摄秒数并采用规范格式：第 1 秒必须是 `01.jpg`，不能写成 `1.jpg`；第 100 秒自然写成 `100.jpg`。同一秒只能存在一种图片格式。

包内 `01.jpg`、`02.jpg` 是可立即运行的交付样例。正式飞行图片进入该目录后，在 `selected_images.txt` 中每行写一个编号或文件名，例如：

```text
01
05.jpg
12
```

## 一条命令

在本目录执行：

```bash
python -m pip install -r requirements.txt
python run_image_pipeline.py
```

不修改清单也可以临时选择：

```bash
python run_image_pipeline.py --select 01 05 12
python run_image_pipeline.py --list
```

默认使用 CPU。确认部署机 GPU 环境后可以传 `--device cuda:0`；设备选择不改变算法、特征或阈值。

## 统一输出

每次运行创建一个新目录，不覆盖历史结果：

```text
Output/run_<UTC时间>/
├── results.json              全部选中图片的统一机器接口
├── results.csv               便于人工查看的同内容表格
└── samples/
    ├── 01/                   01 的 00-12 证据链与 result.json
    └── 05/                   05 的 00-12 证据链与 result.json
```

`results.json` 对每张图片固定输出：

```text
image_id / capture_second / file / status
branch / accepted / prediction / class_prediction / orientation_deg
digit_selector_probability / target_selector_probability
digit_candidate / target_candidate / evidence_dir / error
```

某张图片没有检测框或几何失败时，该条记录写成 `status=error`，其余图片继续处理；CLI 最终返回非零退出码。这样上位机既不会把失败伪装成预测，也不会因单张坏图丢掉整批结果。

## 相机接口

从 `full_dual_head_pipeline` 的上一级运行，或把该上一级加入 `PYTHONPATH`：

```python
from full_dual_head_pipeline import FlightImagePipeline

pipeline = FlightImagePipeline()

# 相机在第 3 秒给出 OpenCV uint8 BGR 帧。
path = pipeline.store_frame(frame, capture_second=3)  # Image/03.jpg

# 只处理挑中的帧；整批只加载一次模型。
report = pipeline.run([1, 3, 8])
print(report.results_json)
```

已有图片也走同一个命名入口：

```python
pipeline.import_image("/camera/export/frame.jpg", capture_second=9)
```

`store_frame()` 默认拒绝覆盖同一秒已有图片，避免飞行数据静默丢失。批量入口固定使用 `auto` 双头 selector，不允许调用方按照文件名预先指定数字或标靶类别。

需要调试单张任意路径时，仍可使用：

```bash
python run_pipeline.py /path/to/image.jpg --output-dir /new/output/path
```

正式对接统一使用 `FlightImagePipeline` 或 `run_image_pipeline.py`。

## 固定流程

```text
Image/数字秒.jpg
        |
        v
selected_images.txt / --select
        |
        v
YOLO: conf=0.15, imgsz=416, 最高置信框
        |
        v
方形 ROI: box 最大边 x 1.6 -> 256x256
        |
        v
五关键点 soft-argmax -> apex + TR/BR/BL/TL
        |
        v
内框外扩 1.25 -> 单应 -> 白区/Otsu/2x2 开运算
              -> safe 边界细长残线清理
        |
        +-- full_mask         256x256
        +-- left_digit_mask   256x128
        `-- right_digit_mask  256x128
                         |
                         v
冻结的最佳双头空间匹配器
        +-- 数字：HOG + 行投影 + 离线线性头
        `-- 标靶：48 个独立“类别-方向”编码全局竞争
                         |
                         v
target selector >= 0.40 -> target
否则 digit selector >= 0.50 -> digit
否则 -> ambiguous
                         |
                         v
Output/<run_id>/results.json
```

标靶不会先汇总 12 类，也不会把同类四方向相加。`01-机枪兵_rot090` 等 48 个编码始终平级竞争，方向只从全局第一名解析。

## 自检

```bash
python verify_assets.py
python best_dual_head_matcher/verify_package.py
python verify_pipeline.py
python verify_pipeline.py --full
```

前三条分别校验整链路关键资产 SHA-256、匹配器内部资产和包内 `Image/01.jpg`、`Image/02.jpg` 的原图端到端结果。`--full` 会重跑归档的 118 张原图，要求 `branch / accepted / prediction / digit_candidate / target_candidate` 五个字段逐例一致；该模式额外依赖外层实验目录中的 `p图合集/`、`evidence/` 和 `best_match_results.csv`。

当前环境全量回归为 `118/118` 五字段一致。三掩膜相对归档的平均 IoU 为 `0.999925 / 0.999954 / 0.999157`；最小值为 `0.998822 / 0.999249 / 0.910822`。右字位最小值来自 039 上游 Otsu 的 6 个像素差异经包围盒归一化后被放大，但最终数字仍为 `49`。这里的 `118/118` 是既有最佳输出的复现率，不是重新统计的真值准确率。

## 自包含资产

```text
models/yolo_well_best.pt       YOLO 检测权重
models/roi_keypoint_best.pt    ROI 五关键点权重
models/roi_keypoint_model.py   关键点网络结构与解码
best_dual_head_matcher/*.npz   58 模板嵌入、数字头和双头 selector
Image/{01,02}.jpg              可直接运行的目录接口样例
tests/reference/...            三掩膜回归基准
```

单独复制或解压整个目录即可运行，不需要学习。只有 118 例历史回归依赖外层实验数据。

## 边界条件

- 输入必须是可解码的 JPG/PNG，或 `uint8 (H,W,3)` OpenCV BGR 数组。
- `Image/` 中同一拍摄秒只能有一个文件，不能同时出现 `01.jpg` 和 `01.png`。
- 输出批次目录只创建一次，程序拒绝覆盖已有结果。
- 无 YOLO 框时记录 `NoDetectionError`；几何或规范化失败时记录 `PipelineError`，不会伪造匹配结果。
- `probability` 和 selector 分数是未校准的排名置信度，不等于统计正确率。
- 匹配端没有 `5 -> 6` 补分、标签特例或在线更新。
- `2x2` 开运算后，只删除靠近 `safe_region` 边界且长边至少为短边 5 倍的连通域；边界带宽为安全区短边的 `4%`。规则不读取文件名、标签或结果表。
- 替换检测模型、关键点模型、ROI 比例或前处理后，必须重新运行全量回归。
