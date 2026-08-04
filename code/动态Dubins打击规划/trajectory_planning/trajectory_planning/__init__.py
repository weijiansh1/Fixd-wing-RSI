"""轨迹规划包：只做规划与制导，投弹点从接口取。

本包覆盖固定翼察打无人机打击链的**飞行侧全部内容**：

* 有界曲率 Dubins 路径内核与顺/逆风攻击轴线；
* 滚动重规划与 PN 切换；
* PN 末制导与冻结释放线直飞；
* 视觉目标时效门限与标称目标回退；
* 任务状态机、投放门控与一次性投放指令。

本包**不含弹道模型**。它通过 :mod:`trajectory_planning.release_point` 中的
``ReleaseLeadProvider`` 接缝取得提前量，因此在没有安装任何投弹包的情况下也能
构建、运行和测试。

生产接入（配合投弹模拟包）::

    from bomb_drop_simulation import LeadModel
    from trajectory_planning import MissionTick, StrikeMissionExecutor

    executor = StrikeMissionExecutor.from_lead_provider(LeadModel.from_fit_summary())
    output = executor.step(MissionTick(navigation=request, payload_armed=True,
                                       release_authorized=True))

独立运行（未标定，仅演示与测试）::

    from trajectory_planning import StrikeMissionExecutor, VacuumLeadProvider

    executor = StrikeMissionExecutor.from_lead_provider(VacuumLeadProvider())
"""

from .contracts import (
    AircraftState,
    GuidanceMode,
    LateralGuidanceCommand,
    MissionEvent,
    MissionEventType,
    MissionOutput,
    MissionState,
    MissionTick,
    PayloadReleaseCommand,
    PlanningRequest,
    PositionENU,
    ResolvedTarget,
    TargetPoint,
    TargetSource,
    Velocity3D,
    VelocityFrame,
    VelocityReference,
    VisionTargetObservation,
    WindENU,
)
from .dubins import (
    DubinsPath,
    PathFamily,
    SampledPath,
    enumerate_dubins_paths,
    shortest_dubins_path,
)
from .guidance import (
    LateralControlConfig,
    PNCommand,
    PNConfig,
    ProportionalNavigation,
    StraightRunController,
    angle_error,
    pn_lateral_command,
    wrap_angle,
)
from .mission import MissionConfig, StrikeMissionExecutor, TERMINAL_STATES
from .models import Pose2D
from .planner import (
    ApproachAxis,
    ApproachMode,
    CandidateTrajectory,
    DynamicDubinsConfig,
    DynamicDubinsPlanner,
    FrozenTerminalState,
    PlannerPhase,
    PlanningUpdate,
    TrajectoryPlan,
    UpdateStatus,
    build_approach_axes,
    plan_dynamic_dubins,
)
from .release_point import (
    ConstantLeadProvider,
    FrozenReleasePlan,
    ReleaseCondition,
    ReleaseGate,
    ReleaseGateConfig,
    ReleaseGateEvaluation,
    ReleaseLead,
    ReleaseLeadProvider,
    ReleasePointSolver,
    ReleaseSolution,
    ReleaseSolutionStatus,
    VacuumLeadProvider,
    unit_direction,
)
from .vision import VisionTargetSelector, VisionTrackConfig

__version__ = "1.0.0"
API_VERSION = "1"

__all__ = [
    "API_VERSION",
    "AircraftState",
    "ApproachAxis",
    "ApproachMode",
    "CandidateTrajectory",
    "ConstantLeadProvider",
    "DubinsPath",
    "DynamicDubinsConfig",
    "DynamicDubinsPlanner",
    "FrozenReleasePlan",
    "FrozenTerminalState",
    "GuidanceMode",
    "LateralControlConfig",
    "LateralGuidanceCommand",
    "MissionConfig",
    "MissionEvent",
    "MissionEventType",
    "MissionOutput",
    "MissionState",
    "MissionTick",
    "PNCommand",
    "PNConfig",
    "PathFamily",
    "PayloadReleaseCommand",
    "PlannerPhase",
    "PlanningRequest",
    "PlanningUpdate",
    "Pose2D",
    "PositionENU",
    "ProportionalNavigation",
    "ReleaseCondition",
    "ReleaseGate",
    "ReleaseGateConfig",
    "ReleaseGateEvaluation",
    "ReleaseLead",
    "ReleaseLeadProvider",
    "ReleasePointSolver",
    "ReleaseSolution",
    "ReleaseSolutionStatus",
    "ResolvedTarget",
    "SampledPath",
    "StraightRunController",
    "StrikeMissionExecutor",
    "TERMINAL_STATES",
    "TargetPoint",
    "TargetSource",
    "TrajectoryPlan",
    "UpdateStatus",
    "VacuumLeadProvider",
    "Velocity3D",
    "VelocityFrame",
    "VelocityReference",
    "VisionTargetObservation",
    "VisionTargetSelector",
    "VisionTrackConfig",
    "WindENU",
    "__version__",
    "angle_error",
    "build_approach_axes",
    "enumerate_dubins_paths",
    "plan_dynamic_dubins",
    "pn_lateral_command",
    "shortest_dubins_path",
    "unit_direction",
    "wrap_angle",
]
