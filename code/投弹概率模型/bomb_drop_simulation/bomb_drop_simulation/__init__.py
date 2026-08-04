"""投弹模拟包：只回答提前量。

本包做两件事，不做第三件：

1. 用分段闭式二次阻力模型预测飘带稳定投放物的落点、飞行时间和撞击速度；
2. 把该弹道折算成**提前量**（纵向 + 横向漂移 + 飞行时间），交给轨迹规划包。

本包不知道目标在哪、不知道航线怎么规划、不计算释放点坐标，也不依赖任何上层包。
接缝定义见 :mod:`bomb_drop_simulation.lead`。

最小调用::

    from bomb_drop_simulation import LeadModel, ReleaseCondition

    model = LeadModel.from_fit_summary()
    lead = model.lead(ReleaseCondition(
        height_m=30.0,
        ground_speed_mps=14.0,
        direction_xy=(1.0, 0.0),
        wind_xy_mps=(2.0, -1.0),
    ))
"""

from .lead import (
    DEFAULT_FIT_SUMMARY,
    LeadEnvelope,
    LeadModel,
    LeadStatus,
    ReleaseCondition,
    ReleaseLead,
    compute_lead,
    load_fitted_parameters,
    unit_direction,
)
from .model import (
    GRAVITY_MPS2,
    BombParameters,
    DropInput,
    DropResult,
    predict_landing,
)

__version__ = "1.0.0"
API_VERSION = "1"

__all__ = [
    "API_VERSION",
    "BombParameters",
    "DEFAULT_FIT_SUMMARY",
    "DropInput",
    "DropResult",
    "GRAVITY_MPS2",
    "LeadEnvelope",
    "LeadModel",
    "LeadStatus",
    "ReleaseCondition",
    "ReleaseLead",
    "__version__",
    "compute_lead",
    "load_fitted_parameters",
    "predict_landing",
    "unit_direction",
]
