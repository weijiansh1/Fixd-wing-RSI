# 前处理对接交接文档

这是 `2026.08.03-handoff.1` 冻结推理包。交接目标是：另一个工程师或 AI 不需要阅读历史实验，只按本文档与 `interface_contract.json` 就能把已有前处理接到匹配器。

## 0. 不可改变的边界

匹配器不接原始 JPG/BGR/RGB，也不负责 YOLO、ROI、五边形、单应矫正或颜色分割。唯一边界是同一块已矫正内容区导出的三张二值掩膜：

```text
one rectified sample
        |
        +-- full_mask          (256, 256)
        +-- left_digit_mask    (256, 128)
        `-- right_digit_mask   (256, 128)
                         |
                  HandoffMatcher
```

核心代码和权重已冻结。对接时不要改 `spatial_match_probabilities.py`、`spatial_features.py` 或三个 `.npz`。

## 1. 解压后自检

Python 要求 `>=3.10`。服务器环境可执行：

```bash
python -m pip install -r requirements.txt
python verify_package.py
```

成功时输出 `"status": "ok"`。自检会验证每个交付文件的 SHA-256、权重张量尺寸、selector 阈值、48 编码空间和三种路由模式。自检只是完整性 smoke test，不伪装成真实准确率测试。

## 2. 前处理字段映射

已验证的归档阶段与新接口映射如下：

| 接口字段 | 归档阶段 | 必须语义 |
|---|---|---|
| `full_mask` | `08_opened_strip_clean.png` / `12_target_256x256.png` | 矫正后完整内容主体 |
| `left_digit_mask` | `10_left_digit_128x256.png` | 前处理已完成分隔符清理、切分和独立归一化的左字位 |
| `right_digit_mask` | `11_right_digit_128x256.png` | 同样规则导出的右字位 |

三张图必须来自同一样本。即使 full 看起来是标靶，`auto` 模式也需要该样本真实的左/右前处理输出，因为两个 selector 会使用左右几何特征。

最重要的禁止项：

```text
WRONG:
left_digit_mask  = full_mask[:, :128]
right_digit_mask = full_mask[:, 128:]

RIGHT:
left_digit_mask  = upstream.left_digit_mask
right_digit_mask = upstream.right_digit_mask
```

归档 `10/11` 不是 full 的简单左右半图。它们经过中间分隔符/干扰清理、字位切分、保持纵横比的独立归一化和居中。如果新前处理还没有等价的字位导出，不要在适配器内猜测或切半；先对齐前处理分布并重做 selector 回归验证。

## 3. 数组接口（推荐）

在进程启动时只加载一次：

```python
import sys
from pathlib import Path

package_root = Path("/opt/best_dual_head_matcher")
sys.path.insert(0, str(package_root))

from handoff_api import load_matcher

matcher = load_matcher(package_root)
```

对每个前处理结果调用：

```python
preprocessed = {
    "full_mask": full_mask,                 # np.ndarray (256, 256)
    "left_digit_mask": left_digit_mask,     # np.ndarray (256, 128)
    "right_digit_mask": right_digit_mask,   # np.ndarray (256, 128)
    "sample_id": "camera-a-000001",
    "stem": "camera-a-000001",
    "source": "camera-a/frame-000001.jpg",
}

result = matcher.predict_preprocessed(preprocessed)  # branch="auto"

if not result["accepted"]:
    # Do not turn ambiguous into a guessed label here.
    handle_ambiguous(result)
elif result["branch"] == "digit":
    consume_two_digit_code(result["prediction"])
else:
    consume_target_code(result["prediction"])
```

`bool`/`0..1`/`0..255` 数组均可，但必须是单通道、白主体黑背景。适配器最终仍由 `MaskInputs` 验证，不会暗中缩放错误尺寸。

## 4. 文件目录接口

前处理也可以每个样本导出：

```text
sample_000001/
|-- full_mask.png
|-- left_digit_mask.png
`-- right_digit_mask.png
```

然后：

```python
result = matcher.predict_directory("/data/sample_000001")
```

或直接使用 CLI：

```bash
python spatial_match_probabilities.py \
  --input-dir /data/sample_000001 \
  --output-json /data/sample_000001/result.json
```

## 5. 输出决策语义

```text
digit selector: p_digit >= 0.50
target selector: p_target >= 0.40

target accepts -> target       (target veto)
else digit accepts -> digit
else -> ambiguous
```

- `accepted=false` 时，`prediction/class_prediction/orientation_deg` 为 `null`；不要从 candidates 自动补一个答案。
- `auto` 模式下，`accepted=true` 表示双头路由接受了输出。强制 `digit/target` 模式按外部任务类型直接返回候选，所以 `accepted` 会为 `true`；若还要判断 selector 自身是否接受，必须读取 `selector.digit_accepted` / `selector.target_accepted`。
- 数字 `prediction` 是左右两位直接拼接，例如 `49`。
- 标靶 `prediction` 是 48 个平级编码之一，例如 `07-坦克_rot090`。最终决策是全局 48 编码 argmax，不是先汇总 12 类再选方向。
- `orientation_deg` 是运行库模板文件的方向编码。外部航向/相机坐标系若不同，只能在业务输出层用已标注方向样本确认后转换，不要改 48 编码的匹配分数。
- 所有 `probability` 是未校准排名置信度，不是统计命中概率。
- 回归时 `branch/accepted/prediction/class_prediction/orientation_deg` 必须严格相等。OpenCV/NumPy 的诊断浮点可能因执行路径或平台出现末位舍入差，使用 `atol=1e-6, rtol=1e-5` 比较，不要比较整段 JSON 字节。

`branch="digit"` / `branch="target"` 是任务上下文已保证类型时的强制模式。强制模式会返回该头候选，即使 selector 不接受；不要把它用作降阈值手段。

## 6. 不可偷换的最佳方法

交付包保留的是最后确认版：

- 数字：左/右独立线性 HOG + 模板 HOG + 水平行投影融合。
- 标靶：48 独立方向编码的 HOG + 4 维轮廓拓扑距离，每编码只在 `-8/0/+8` 小倾斜内取最优。
- 路由：两个独立 selector，target veto。
- 没有四方向类别求和、没有 `5 -> 6` logit 补偿、没有任何标签特例、没有在线学习。

## 7. 对接验收清单

```text
[ ] 解压后 verify_package.py 输出 status=ok
[ ] 引擎在进程启动时加载一次，不是每帧加载
[ ] 三张掩膜来自同一 ROI/同一单应矫正结果
[ ] 尺寸严格为 256x256 / 256x128 / 256x128
[ ] 单通道，白主体、黑背景
[ ] left/right 是前处理字位输出，不是 full 简单切半
[ ] 用至少一组真实数字和一组真实标靶做端到端回归
[ ] 离散输出严格相等；诊断浮点按约定容差比较
[ ] 业务层明确处理 ambiguous，不暗中取 candidate 第一名
[ ] 外部方向坐标系已用带方向真值的样本确认
[ ] 没有重新训练、改权重、改阈值或增加标签补偿
```

## 8. 机器可读文件

- `interface_contract.json`：输入、路由、输出、异常和冻结参数。
- `PACKAGE_MANIFEST.json`：交付文件字节数和 SHA-256。
- `handoff_api.py`：前处理映射的唯一代码适配层。
- `verify_package.py`：一键完整性与运行时自检。

新工程固定依赖 `handoff_api.load_matcher()`；`matcher_api.InferenceEngine` 是冻结核心的低层入口，不要再包一套会改变路由或分数的业务适配器。

若文档与代码出现冲突，输入强约束以 `MaskInputs` 为准，决策以冻结的 `InferenceEngine` 为准；不得通过修改匹配分数来迁就新前处理分布。
