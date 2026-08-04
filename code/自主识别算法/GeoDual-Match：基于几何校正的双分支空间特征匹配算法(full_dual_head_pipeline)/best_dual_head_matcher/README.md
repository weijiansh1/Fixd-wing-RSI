# 最佳双头空间匹配器

> 对外交接请先阅读 `HANDOFF.md`，并运行 `python verify_package.py`。
> `interface_contract.json` 是给程序和 AI 读取的机器可读接口契约。

本目录是当前唯一保留的数字/标靶匹配实现。运行时只依赖 NumPy、OpenCV 和本目录内的 `.npz` 数值资产，不需要 58 张源模板 PNG。

先明确最重要的边界：

- 已经完成检测、透视矫正和二值化的新样本，现在可以直接调用。
- 一张完全原始的 JPG/BGR 帧，当前不能直接交给本匹配器。它必须先经过 YOLO/ROI、五边形几何、单应矫正和掩膜导出。
- 这个分层是刻意的：匹配器只负责识别，不对上游几何失败做隐式猜测。

## 目录内容

| 文件 | 作用 |
|---|---|
| `matcher_api.py` | 应用程序应导入的稳定 Python API |
| `handoff_api.py` | 前处理输出到冻结引擎的显式交接适配器 |
| `HANDOFF.md` | 完整前处理对接、语义和验收清单 |
| `interface_contract.json` | 机器可读的输入/输出/路由/异常契约 |
| `verify_package.py` | 交付文件完整性和运行时 smoke test |
| `PACKAGE_MANIFEST.json` | 交付文件字节数和 SHA-256 |
| `requirements.txt` | 最小运行时依赖范围 |
| `spatial_match_probabilities.py` | 推理实现、单样本 CLI、批处理和 selector 重建入口 |
| `spatial_features.py` | 本地化的 HOG、形状特征、连通域和线性模型前向 |
| `build_template_embeddings.py` | 只在更换源模板时，把 58 张 PNG 重建为嵌入库 |
| `template_embeddings.npz` | 58 张模板的 HOG、行投影、轮廓、标签和源文件哈希 |
| `digit_classifier.npz` | 合成数据离线训练的左/右数字 HOG 线性分类器 |
| `head_selectors.npz` | 离线训练的 digit/target 双头有效性 selector |

实验工作区中的 `匹配库/`、`evidence/`、`best_match_results.*` 和 `summary.*` 都不是运行包依赖。正常推理不读取它们，也不读取任何人工真值。

## 输入契约

`MaskInputs` 是匹配器和上游前处理之间的唯一工程契约。

| 输入 | 尺寸 `(H, W)` | 语义 |
|---|---:|---|
| `full_mask` | `(256, 256)` | 矫正后内容区的完整主体掩膜，供标靶头使用 |
| `left_digit_mask` | `(256, 128)` | 同一内容区的左字位掩膜 |
| `right_digit_mask` | `(256, 128)` | 同一内容区的右字位掩膜 |

三张图都必须是单通道，白色主体 `255`、黑色背景 `0`。API 也接受 `bool` 或 `0..1` 数组，但会立即规范为 `uint8 0/255`。以下错误会直接拒绝：

- 把原始 BGR/RGB 图当掩膜传入。
- 尺寸不是 `256x256 / 256x128 / 256x128`。
- 黑白极性反了，导致前景占比过大。
- 完整掩膜为空，或左右掩膜同时为空。

不在匹配器内自动拉伸错误尺寸。selector 是在这些固定尺寸、固定形态学核下训练的，暗中缩放会改变分布。

新工程目录建议使用以下文件名：

```text
sample_001/
|-- full_mask.png
|-- left_digit_mask.png
`-- right_digit_mask.png
```

为兼容归档 evidence，`infer_directory()` 也识别 `08_opened_strip_clean.png`、`10_left_digit_128x256.png` 和 `11_right_digit_128x256.png`。

## 命令行接口

在解压后的运行包目录执行。输入一个规范目录：

```bash
python spatial_match_probabilities.py \
  --input-dir /path/to/sample_001 \
  --output-json /path/to/sample_001/result.json
```

显式输入三张掩膜：

```bash
python spatial_match_probabilities.py \
  --full-mask /path/to/full_mask.png \
  --left-mask /path/to/left_digit_mask.png \
  --right-mask /path/to/right_digit_mask.png \
  --sample-id sample_001 \
  --output-json /path/to/result.json
```

默认 `--branch auto`。如果任务上下文已经保证类型，可以用 `--branch digit` 或 `--branch target` 锁头。锁头只改变最终选择，输出仍保留另一头的诊断结果。

## Python 接口

新前处理工程首选导入 `handoff_api`；它只负责固定字段映射，并原样委托冻结的 `InferenceEngine`。引擎应在进程启动时创建一次，后续复用，不要每帧重新加载嵌入和权重。

```python
from pathlib import Path

from handoff_api import load_matcher

root = Path("/path/to/best_dual_head_matcher")
matcher = load_matcher(root)

result = matcher.predict_files(
    "/path/to/full_mask.png",
    "/path/to/left_digit_mask.png",
    "/path/to/right_digit_mask.png",
    sample_id="sample_001",
)

if result["accepted"]:
    print(result["branch"], result["prediction"])
else:
    print("ambiguous")
```

已在内存中的 NumPy 掩膜直接使用：

```python
result = matcher.predict_masks(
    full_mask,
    left_digit_mask,
    right_digit_mask,
    sample_id="sample_001",
    stem="camera_a_0001",
    source="camera_a/0001.jpg",
)
```

需要低层类型接口时，也可以从 `matcher_api` 导入 `MaskInputs` 和 `InferenceEngine`。`matcher.model_info()` 返回模型路径、张量尺寸和 selector 阈值，可用于启动自检。

## 原始图像怎么接

完整链路应是：

```text
raw JPG / camera BGR frame
        |
        v
YOLO target detection + colour
        |
        v
ROI crop + pentagon geometry
        |
        v
homography rectification + content extraction
        |
        v
threshold / cleanup / fixed split
        |
        +-- full_mask          (256, 256)
        +-- left_digit_mask    (256, 128)
        `-- right_digit_mask   (256, 128)
                         |
                 stable MaskInputs boundary
                         |
                         v
                  InferenceEngine
```

旧 `实验-vision` 中有 YOLO + 五边形 + 单应矫正代码，但它导出的中间图与本次 `08/10/11` 全量实验并非已证明的同一分布。因此本目录没有把旧前处理强行接成一个看似可用的 `infer_raw_jpg()`。在它通过新图人工标注和独立回归前，那样的接口会给出假确定性。

## 1. 现在有学习吗？

有离线学习，没有在线学习。

| 部分 | 是否学习 | 数据/用途 |
|---|---|---|
| 数字 HOG 线性头 | 是，离线 | 由模板生成的合成面板训练，固化在 `digit_classifier.npz` |
| digit selector | 是，离线 | 89 张 certain 真实标签的空间特征和数字头置信度，逻辑回归 |
| target selector | 是，离线 | 同一批标签的空间特征和标靶头置信度，独立逻辑回归 |
| 数字模板 HOG / 标靶 HOG+轮廓 | 否 | 确定性模板嵌入和距离计算 |
| 每次 `infer_*()` | 否 | 只做前向计算，不修改权重、模板或阈值 |

正常推理不传真值，也不会把新图自动加入训练集。只有显式执行 `--rebuild-selectors --trusted-labels ...` 才会重新学习 selector。

如果未来接入原始帧，上游 YOLO 也是已训练模型，但它不属于当前 `InferenceEngine` 的核心匹配层。

## 2. 现在靠哪些值匹配？匹配库是 JSON 吗？

不是 JSON，也不再是运行时 PNG 库。

- 持久化匹配库是 `template_embeddings.npz`，引擎初始化时直接读数值张量。
- 58 张 PNG 只是离线建库源文件，生成 `.npz` 后不需要部署。
- 数字库嵌入张量是 `10 x 5 x 1764`：10 个数字，每个 `-8/-4/0/+4/+8` 度，每个 1764 维 HOG。
- 数字行投影张量是 `10 x 5 x 64`。
- 标靶库嵌入张量是 `48 x 3 x 1764`：48 个独立方向编码，每个 `-8/0/+8` 度容差。
- 标靶另有 `48 x 3 x 4` 轮廓张量：占比、延展度、孔洞数和紧致度。
- `.npz` 内保留了 58 个源文件的名称、字节数和 SHA-256，可以追溯建库输入。
- `digit_classifier.npz` 和 `head_selectors.npz` 是数值模型权重，也不是模板 JSON。
- `best_match_results.json` 只是结果文件，删掉它不会影响下次匹配。

selector 共构造 46 个候选特征：左/右/全图各 9 个几何量、5 个左右关系量、数字头置信量，以及48编码的 top/margin/entropy、最佳绝对距离、距离差、HOG 距离和轮廓距离。digit selector 只看原始空间量+数字头，共 39 维；target selector 只看原始空间量+48编码头，也是 39 维。两个 selector 不用对方头的分数，也不计算四方向类别聚合。

## 3. 一张图输入后如何嵌入和匹配？

总流程：

```text
three validated masks
        |
        +---------------- digit head ----------------+
        | left/right: keep largest component         |
        | close -> bbox crop -> aspect keep -> 64x64 |
        | HOG(1764) + horizontal row profile(64)     |
        | learned HOG + template HOG + row fusion    |
        | left/right probability product -> 00..99   |
        +---------------------------------------------+
        |
        +---------------- target head ----------------+
        | full: small/line/edge fragment cleanup      |
        | bbox crop -> aspect keep -> centred 64x64   |
        | HOG(1764) + 4 silhouette topology values    |
        | compare all 48 codes, each with 3 tilts     |
        | global 48-code argmax                       |
        +---------------------------------------------+
        |
        +-- digit selector: 39-D logistic probability
        +-- target selector: 39-D logistic probability
        |
target accepted -> target
else digit accepted -> digit
else -> ambiguous
```

HOG 不是神经网络嵌入。它在 `64x64` 网格上使用 `8x8` cell、9 个无符号梯度方向、`2x2` block 和 L2-Hys 归一化，最终得到 `7 x 7 x 2 x 2 x 9 = 1764` 维。它保留了梯度出现在哪个空间 cell，而不做原始像素 XOR。

数字头对每个字位做如下融合：

```text
spatial_HOG_log_score = 0.7 * learned_HOG + 0.3 * template_HOG
final_log_score       = 0.5 * spatial_HOG + 0.5 * row_profile
two_digit_probability = P(left_digit) * P(right_digit)
```

标靶头对每个 48 方向编码计算：

```text
distance = min_over_tilts(
    1 - cosine(HOG_query, HOG_template)
    + 0.5 * mean_abs_diff(4_shape_values)
)
probability = softmax(-distance / 0.05)
prediction  = global_argmax(all_48_codes)
```

这里的 softmax 只把同一候选空间的距离转成归一化排名分数，会丢失绝对拟合质量。因此 target selector 同时使用全局胜出编码的总距离、HOG 距离、轮廓距离和与第二名的距离差。这些仍是48编码空间的直接量，不是四方向求和。当前代码没有 `5 -> 6` 的 logit 补偿，也没有任何标签特例。

例如归档样本 `039_PaoDao_RED_255(1)`：

```text
08 full + 10 left + 11 right
        |
left canonical -> HOG/row -> 4
right canonical -> HOG/row -> 9
digit candidate -> 49, joint score 0.98624
target candidate -> 03-多旋翼_rot090, score 0.24255
        |
digit selector 0.84865 >= 0.50
target selector 0.01197 <  0.40
        |
output: digit / 49
```

对 `113_PingDi_RED_76(1)`，digit selector 为 `0.29356`，target selector 为 `0.89658`，最终是 `01-机枪兵_rot000`。这一结论来自同样的全局 48 编码比较，不是先求 12 类再选方向。

## 输出语义

| 字段 | 语义 |
|---|---|
| `branch` | `digit` / `target` / `ambiguous` |
| `accepted` | `auto` 下表示路由接受；强制头模式下固定为 `true`，selector 自身状态见 `selector.*_accepted` |
| `prediction` | 数字整牌，或完整的“类别+方向”标靶编码 |
| `class_prediction` | 数字整牌，或从全局胜出编码解析出的标靶类别 |
| `orientation_deg` | 标靶方向 `0/90/180/270`；数字为 `null` |
| `selector` | 双 selector 概率、阈值接受状态和自动分支 |
| `candidates` | 数字和标靶两头的完整 top5/概率诊断 |

所有 matcher softmax 和 selector 概率都是未校准的排名置信度，不是“统计上有同样数值的正确率”。要把它解释为命中概率，必须另外使用独立留出集做校准。

## 最佳决策规则

```text
digit selector accepts when p_digit >= 0.50
target selector accepts when p_target >= 0.40

if target accepts:
    choose target       # target vetoes pseudo-digits produced by splitting an icon
elif digit accepts:
    choose digit
else:
    ambiguous
```

标靶的 `12 x 4 = 48` 张方向图是 48 个平级标靶编码。代码不计算四个方向求和，不生成另一套 12 类排名；类别和方向都从全局胜出的完整编码直接解析。

## 验证和回归

89 张 certain 标签按 `PaoDao_RED / PingDi_BLUE / PingDi_RED` 采集域做 leave-one-capture-domain-out 审计：

| 项目 | 结果 |
|---|---:|
| digit selector 接受真数字 | 54/54 |
| target selector 接受真标靶 | 35/35 |
| target selector 误接受数字 | 0/54 |
| 自动分支正确 | 89/89 |
| 自动输出已有标签正确 | 89/89 |
| 已知分支下数字整牌 | 54/54 |
| 已知分支下数字单字 | 108/108 |
| 由全局编码派生的标靶类别 | 35/35 |

已有真值没有标靶方向，所以不能宣称 48 编码方向准确率。这 89 张仍是小数据审计，不是全新独立测试集。

本地化运行时模块和公开 API 后，已重跑 118 张 evidence：`67 digit / 51 target / 0 ambiguous`，与整理前的 118 个分支、标签和方向决策全部一致。

运行包启动自检：

```bash
python -c "from matcher_api import InferenceEngine; print(InferenceEngine.from_experiment().model_info())"
```

完整回归测试依赖源工作区的 `evidence/`，不放入最小运行 ZIP。

## 环境和重建

正常推理：

```bash
python -m pip install -r requirements.txt
```

只有更换 58 张源模板时才需要重建嵌入库：

```bash
python build_template_embeddings.py \
  --template-root /path/to/58-template-pngs \
  --output template_embeddings.npz
```

新库会在加载时校验格式版本、标签、角度、张量尺寸、有限数值和 58 文件源清单。改模板后应在带真值的独立数据上重做回归，不能只因为张量可以加载就认为精度不变。

只有重建 selector 才额外需要 scikit-learn：

```bash
python -m pip install scikit-learn
python spatial_match_probabilities.py \
  --rebuild-selectors \
  --trusted-labels ../实验-vision/content_rectangles/labels.json
```

正常推理时不要传 `--trusted-labels`。重建命令会重新做留采集域审计，并覆盖 `head_selectors.npz`；这是显式的离线训练操作，不是日常推理步骤。
