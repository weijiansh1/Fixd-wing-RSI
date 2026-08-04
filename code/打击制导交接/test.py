import numpy as np
import matplotlib.pyplot as plt
import math
import json
from pathlib import Path

from bomb_model import BombParameters, DropInput, predict_landing


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# =====================================================
# 参数
# =====================================================

dt = 0.05
T_sim = 80

V = 15.0
R_turn = 40.0

Lf = 20.0

R_attack = 70.0

PN_N = 4.0
# PN 段把法向加速度直接作用于恒速质点；该上限与原最小转弯半径等价。
MAX_NORMAL_ACCEL_MPS2 = V**2/R_turn

PLOT_FIRST_REPLAN_DEBUG = False

DUBINS_EPS = 1e-10
# 滚动重规划的温和保护：优先保持当前构型；新方案不得让“已保留前段 + 新尾段”
# 明显长于旧完整路径。它只排除突变的大绕圈，不妨碍正常的平缓动态变化。
REPLAN_MIN_EXTRA_LENGTH_M = 45.0
REPLAN_MAX_EXTRA_RATIO = 0.25

# PN 接近目标后冻结纵向投放解，随后直飞；避免在近距离持续移动释放点。
# 冻结距离不再写死：按当前纵向提前量再加一个小余量。例如提前量 23 m 时，
# 在距目标约 30 m 处冻结；这样既不会过早锁死解，也留出对正航向的距离。
FREEZE_SAFETY_MARGIN_M = 7.0
FREEZE_MIN_DISTANCE_M = 10.0
FREEZE_ALIGNMENT_TOLERANCE_DEG = 4.0
MAX_FREEZE_STRAIGHT_DISTANCE = 110.0
POST_RELEASE_STRAIGHT_DISTANCE = 25.0
NO_DROP_STRAIGHT_DISTANCE = 45.0
MAX_ATTACK_CYCLES = 2
RETURN_ARRIVAL_RADIUS_M = 2.0

DROP_HEIGHT_M = 30.0
BOMB_FIT_SUMMARY = Path("bomb_fit_analytic") / "fit_summary.json"
SAVE_FIGURES = True
TRAJECTORY_FIGURE = "dynamic_dubins_pn_trajectory.png"
ERROR_FIGURE = "dynamic_guidance_lateral_error.png"

# MuJoCo 拟合样本覆盖范围。超出该范围时，均值弹道可能仍能计算，
# 但不再允许它驱动自动释放决策。
MODEL_VALID_HEIGHT_RANGE_M = (25.0, 35.0)
MODEL_VALID_SPEED_RANGE_MPS = (12.0, 15.0)
MODEL_VALID_WIND_SPEED_MAX_MPS = 4.0

# 默认测试风保持在拟合域内，并用较慢的连续变化模拟背景风。
TEST_WIND_SPEED_BASE_MPS = 2.0
TEST_WIND_SPEED_AMPLITUDE_MPS = 0.6
TEST_WIND_SPEED_RATE_RAD_S = 0.035
TEST_WIND_DIRECTION_BASE_DEG = 120.0
TEST_WIND_DIRECTION_AMPLITUDE_DEG = 5.0
TEST_WIND_DIRECTION_RATE_RAD_S = 0.020

# =====================================================
# 初始状态
# =====================================================

START_POS = np.array([0., 0.])
START_PSI = np.pi/2


TARGET = np.array([50., 50.])


def load_fitted_bomb_parameters():
    """读取全量 MuJoCo 拟合得到的真实投弹模型参数。"""
    if not BOMB_FIT_SUMMARY.exists():
        raise FileNotFoundError(
            f"未找到投弹拟合结果：{BOMB_FIT_SUMMARY}。请先运行 fit_bomb_model.py。"
        )
    with BOMB_FIT_SUMMARY.open(encoding="utf-8") as file:
        summary = json.load(file)
    return BombParameters(**summary["parameters"]), summary


def calculate_longitudinal_drop_prediction(release_pos, current_wind, bomb_params):
    """沿“飞机—目标”连线计算纵向提前量，不参与 PN 横向瞄准。"""
    target_line = TARGET-release_pos
    range_to_target = np.linalg.norm(target_line)
    if range_to_target < 1e-8:
        target_direction = np.array([1.0, 0.0])
    else:
        target_direction = target_line/range_to_target
    predicted_landing,result=calculate_drop_for_direction(
        release_pos,target_direction,current_wind,bomb_params
    )
    displacement = predicted_landing-release_pos
    # 保留符号：逆风强到弹体相对地面倒退时，提前量为负，预释放点位于目标之后。
    longitudinal_lead = float(np.dot(displacement, target_direction))
    pre_release_point = TARGET-longitudinal_lead*target_direction
    return pre_release_point, predicted_landing, result, longitudinal_lead, target_direction


def freeze_distance_from_lead(longitudinal_lead):
    """给冻结段留出有限余量；负提前量也按绝对值保留越过目标的空间。"""
    return max(
        FREEZE_MIN_DISTANCE_M,
        abs(float(longitudinal_lead))+FREEZE_SAFETY_MARGIN_M,
    )


def model_validity_gate(current_wind):
    """检查本次投放是否仍处于用于拟合弹道模型的输入域内。"""
    reasons=[]
    low_height,high_height=MODEL_VALID_HEIGHT_RANGE_M
    low_speed,high_speed=MODEL_VALID_SPEED_RANGE_MPS
    wind_speed=float(np.linalg.norm(current_wind))
    if not low_height<=DROP_HEIGHT_M<=high_height:
        reasons.append(f"高度 {DROP_HEIGHT_M:.1f} m 超出 {low_height:.0f}–{high_height:.0f} m")
    if not low_speed<=V<=high_speed:
        reasons.append(f"速度 {V:.1f} m/s 超出 {low_speed:.0f}–{high_speed:.0f} m/s")
    if wind_speed>MODEL_VALID_WIND_SPEED_MAX_MPS:
        reasons.append(f"风速 {wind_speed:.2f} m/s 超出 {MODEL_VALID_WIND_SPEED_MAX_MPS:.1f} m/s")
    return len(reasons)==0,reasons


def replan_extra_length_limit(current_total_length):
    """给不同尺度的进场路径一个随路径长度变化的切换余量。"""
    return max(
        REPLAN_MIN_EXTRA_LENGTH_M,
        REPLAN_MAX_EXTRA_RATIO*float(current_total_length),
    )


def calculate_drop_for_direction(release_pos, flight_direction, current_wind, bomb_params):
    """以给定的冻结直飞方向预测投弹落点。"""
    direction=flight_direction/np.linalg.norm(flight_direction)
    result = predict_landing(
        DropInput(
            height_m=DROP_HEIGHT_M,
            # PN 横向段假定后续能修正为直指目标，因此用目标连线方向估计弹道。
            speed_x_mps=V*direction[0],
            speed_y_mps=V*direction[1],
            wind_x_mps=current_wind[0],
            wind_y_mps=current_wind[1],
            release_x_m=release_pos[0],
            release_y_m=release_pos[1],
        ),
        bomb_params,
    )
    if not result.success:
        raise RuntimeError(f"投弹模型计算失败：{result.message}")
    predicted_landing = np.array([result.landing_x_m, result.landing_y_m])
    return predicted_landing,result


# =====================================================
# 风
# =====================================================

def wind(t):

    speed = (
        TEST_WIND_SPEED_BASE_MPS
        +TEST_WIND_SPEED_AMPLITUDE_MPS*np.sin(TEST_WIND_SPEED_RATE_RAD_S*t)
    )

    direction = (
        np.deg2rad(TEST_WIND_DIRECTION_BASE_DEG)
        +np.deg2rad(TEST_WIND_DIRECTION_AMPLITUDE_DEG)
        *np.sin(TEST_WIND_DIRECTION_RATE_RAD_S*t)
    )

    return np.array([
        speed*np.cos(direction),
        speed*np.sin(direction)
    ])



# =====================================================
# 工具函数
# =====================================================

def mod2pi(x):
    return x%(2*np.pi)



def angle_diff(a,b):

    return np.arctan2(
        np.sin(a-b),
        np.cos(a-b)
    )



# =====================================================
# 攻击入口
# =====================================================

def attack_candidates(W):

    ew=W/np.linalg.norm(W)

    result=[]

    for name,d in [
        ("HEAD",-ew),
        ("TAIL",ew)
    ]:

        entry=TARGET-R_attack*d

        yaw=np.arctan2(
            d[1],
            d[0]
        )

        result.append(
            (
                name,
                entry,
                yaw
            )
        )

    return result



# =====================================================
# Dubins
# =====================================================


def LSL(a,b,d):

    tmp=d*d+2-2*np.cos(a-b)+2*d*(np.sin(a)-np.sin(b))

    if tmp<-DUBINS_EPS:return None

    p=np.sqrt(max(0.0,tmp))

    t=mod2pi(
        np.arctan2(
            np.cos(b)-np.cos(a),
            d+np.sin(a)-np.sin(b)
        )-a
    )

    q=mod2pi(
        b-a-t
    )

    return t,p,q



def RSR(a,b,d):

    tmp=d*d+2-2*np.cos(a-b)-2*d*(np.sin(a)-np.sin(b))

    if tmp<-DUBINS_EPS:return None

    p=np.sqrt(max(0.0,tmp))

    t=mod2pi(
        a-
        np.arctan2(
            np.cos(a)-np.cos(b),
            d-np.sin(a)+np.sin(b)
        )
    )

    q=mod2pi(
        -b+a-t
    )

    return t,p,q



def LSR(a,b,d):

    tmp=d*d-2+2*np.cos(a-b)+2*d*(np.sin(a)+np.sin(b))

    if tmp<-DUBINS_EPS:return None

    p=np.sqrt(max(0.0,tmp))

    tmp2=(
        np.arctan2(
            -np.cos(a)-np.cos(b),
            d+np.sin(a)+np.sin(b)
        )
        -np.arctan2(-2,p)
    )

    t=mod2pi(-a+tmp2)

    q=mod2pi(-b+tmp2)

    return t,p,q



def RSL(a,b,d):

    tmp=d*d-2+2*np.cos(a-b)-2*d*(np.sin(a)+np.sin(b))

    if tmp<-DUBINS_EPS:return None

    p=np.sqrt(max(0.0,tmp))

    tmp2=(
        np.arctan2(
            np.cos(a)+np.cos(b),
            d-np.sin(a)-np.sin(b)
        )
        -np.arctan2(2,p)
    )

    t=mod2pi(a-tmp2)

    q=mod2pi(b-tmp2)

    return t,p,q



def RLR(a,b,d):

    tmp=(
        6-d*d+2*np.cos(a-b)
        +2*d*(np.sin(a)-np.sin(b))
    )/8

    if abs(tmp)>1+DUBINS_EPS:return None

    p=mod2pi(2*np.pi-np.arccos(np.clip(tmp,-1,1)))

    t=mod2pi(
        a-
        np.arctan2(
            np.cos(a)-np.cos(b),
            d-np.sin(a)+np.sin(b)
        )
        +p/2
    )

    q=mod2pi(a-b-t+p)

    return t,p,q



def LRL(a,b,d):

    tmp=(
        6-d*d+2*np.cos(a-b)
        +2*d*(-np.sin(a)+np.sin(b))
    )/8

    if abs(tmp)>1+DUBINS_EPS:return None

    p=mod2pi(2*np.pi-np.arccos(np.clip(tmp,-1,1)))

    t=mod2pi(
        -a-
        np.arctan2(
            np.cos(a)-np.cos(b),
            d+np.sin(a)-np.sin(b)
        )
        +p/2
    )

    q=mod2pi(b-a-t+p)

    return t,p,q



PATH_FAMILIES={
    "LSL":LSL,
    "RSR":RSR,
    "LSR":LSR,
    "RSL":RSL,
    "RLR":RLR,
    "LRL":LRL
}



def dubins_candidates(start,end,path_type=None):

    x0,y0,yaw0=start
    x1,y1,yaw1=end


    dx=x1-x0
    dy=y1-y0


    D=np.hypot(dx,dy)

    theta=np.arctan2(dy,dx)


    d=D/R_turn


    alpha=mod2pi(
        yaw0-theta
    )

    beta=mod2pi(
        yaw1-theta
    )


    paths=[]


    planners=(
        [(path_type,PATH_FAMILIES[path_type])]
        if path_type is not None
        else PATH_FAMILIES.items()
    )

    for name,func in planners:

        res=func(
            alpha,
            beta,
            d
        )

        if res is None:
            continue

        t,p,q=res

        paths.append(
            (
                name,
                t*R_turn,
                p*R_turn,
                q*R_turn
            )
        )


    return paths



def dubins_plan(start,end,path_type=None):

    paths=dubins_candidates(start,end,path_type)

    if not paths:
        return None


    return min(paths,key=lambda x:sum(x[1:]))



# =====================================================
# 路径采样
# =====================================================

def propagate(x,y,yaw,mode,L):

    # 细采样避免前视点在离散路径点间跳动，造成伪 LOS 锯齿。
    step=0.1

    X=[]
    Y=[]
    YAW=[]


    travelled=0.0

    while travelled<L:

        ds=min(step,L-travelled)

        X.append(x)
        Y.append(y)
        YAW.append(yaw)


        if mode=="S":

            x+=ds*np.cos(yaw)
            y+=ds*np.sin(yaw)


        elif mode=="L":

            old=yaw

            yaw+=ds/R_turn

            x+=R_turn*(np.sin(yaw)-np.sin(old))

            y+=R_turn*(np.cos(old)-np.cos(yaw))


        elif mode=="R":

            old=yaw

            yaw-=ds/R_turn

            x+=R_turn*(np.sin(old)-np.sin(yaw))

            y+=R_turn*(np.cos(yaw)-np.cos(old))


        travelled+=ds


    X.append(x)
    Y.append(y)
    YAW.append(yaw)


    return x,y,yaw,X,Y,YAW




def sample_dubins(start,path):

    x,y,yaw=start

    name,l1,l2,l3=path

    X=[]
    Y=[]
    YAW=[]


    for m,L in zip(
        name,
        [l1,l2,l3]
    ):

        x,y,yaw,xs,ys,yaws=propagate(
            x,y,yaw,m,L
        )

        X+=xs
        Y+=ys
        YAW+=yaws


    return (
        np.array(X),
        np.array(Y),
        np.array(YAW)
    )


def sample_straight_segment(start,length):
    """采样固定航向直飞段，并返回末端位姿。"""
    x,y,yaw,xs,ys,yaws=propagate(start[0],start[1],start[2],"S",max(0.0,length))
    return (np.array(xs),np.array(ys),np.array(yaws)),np.array([x,y,yaw])


def build_tail_branch(start,direction,straight_length,return_entry,return_yaw):
    """为展示用生成直飞后返回入口的 Dubins 尾迹分支。"""
    heading=np.arctan2(direction[1],direction[0])
    straight,end_pose=sample_straight_segment(
        np.array([start[0],start[1],heading]),straight_length
    )
    return_path=dubins_plan(end_pose,np.array([return_entry[0],return_entry[1],return_yaw]))
    return_segment=sample_dubins(end_pose,return_path) if return_path is not None else None
    return straight,return_segment


def interpolate_sampled_path(path,arc_lengths,distance_m):
    """沿已采样 Dubins 曲线按弧长取位姿，用于理想底层航迹跟踪。"""
    distance_m=float(np.clip(distance_m,0.0,arc_lengths[-1]))
    index=int(np.searchsorted(arc_lengths,distance_m,side="right"))
    if index<=0:
        return np.array([path[0][0],path[1][0],path[2][0]])
    if index>=len(arc_lengths):
        return np.array([path[0][-1],path[1][-1],path[2][-1]])
    start_distance=arc_lengths[index-1]
    segment_length=arc_lengths[index]-start_distance
    fraction=0.0 if segment_length<DUBINS_EPS else (distance_m-start_distance)/segment_length
    yaw=path[2][index-1]+fraction*angle_diff(path[2][index],path[2][index-1])
    return np.array([
        path[0][index-1]+fraction*(path[0][index]-path[0][index-1]),
        path[1][index-1]+fraction*(path[1][index]-path[1][index-1]),
        yaw,
    ])



def plot_first_replan_debug(path,pos,psi,join,candidates,t):

    start=join
    goal=join[:2]

    print(
        "首次重规划调试",
        "飞机位置：",np.round(pos,2),
        "前视点：",np.round(goal,2),
        "航向(度)：",round(np.rad2deg(psi),1)
    )

    plt.figure(figsize=(10,9))

    plt.plot(
        path[0],path[1],
        color="0.7",
        linestyle="--",
        linewidth=2,
        label="当前 Dubins 路径"
    )

    colors={"HEAD":"tab:blue","TAIL":"tab:orange"}
    styles={
        "LSL":"-","RSR":"--","LSR":"-.","RSL":":",
        "RLR":(0,(3,1,1,1)),"LRL":(0,(5,1))
    }

    for entry_name,entry,yaw in candidates:

        end=np.array([entry[0],entry[1],yaw])

        for new_path in dubins_candidates(start,end):

            new_sample=sample_dubins(start,new_path)

            plt.plot(
                new_sample[0],new_sample[1],
                color=colors[entry_name],
                linestyle=styles[new_path[0]],
                linewidth=2,
                alpha=0.85,
                label=(
                    f"{entry_name}-{new_path[0]} "
                    f"({sum(new_path[1:]):.1f} m)"
                )
            )

        plt.scatter(
            entry[0],entry[1],
            color=colors[entry_name],
            marker="x",
            s=100,
            linewidths=3,
            label=f"{entry_name} 入口"
        )

    plt.scatter(
        pos[0],pos[1],
        color="red",
        s=80,
        zorder=5,
        label="重规划时飞机位置"
    )

    plt.quiver(
        pos[0],pos[1],
        np.cos(psi),np.sin(psi),
        color="red",
        scale=10,
        width=0.006
    )

    plt.scatter(
        goal[0],goal[1],
        color="magenta",
        marker="*",
        s=180,
        zorder=5,
        label="前视规划点"
    )

    plt.quiver(
        join[0],join[1],
        np.cos(join[2]),np.sin(join[2]),
        color="magenta",
        scale=10,
        width=0.006
    )

    plt.scatter(
        TARGET[0],TARGET[1],
        color="black",
        marker="*",
        s=200,
        label="目标"
    )

    plt.axis("equal")
    plt.grid()
    plt.legend(fontsize=9,ncol=2)
    plt.title(f"首次重规划的全部 Dubins 候选构型（t={t:.1f}s）")



# =====================================================
# join
# =====================================================

def nearest_index(path,pos,min_index=0):

    X,Y,_=path

    min_index=int(np.clip(min_index,0,len(X)-1))

    d=np.hypot(
        X[min_index:]-pos[0],
        Y[min_index:]-pos[1]
    )

    return min_index+np.argmin(d)



# =====================================================
# 前视
# =====================================================

def lookahead_index(path,pos,L,min_index=0):

    X,Y,_=path

    idx=nearest_index(
        path,
        pos,
        min_index
    )


    for i in range(idx,len(X)):

        if np.hypot(
            X[i]-pos[0],
            Y[i]-pos[1]
        )>L:

            return i


    return len(X)-1



def lookahead(path,pos,L,min_index=0):

    X,Y,_=path

    idx=lookahead_index(path,pos,L,min_index)

    return np.array([
        X[idx],
        Y[idx]
    ])



def path_length_to_index(path,index):

    X,Y,_=path

    return np.sum(np.hypot(
        np.diff(X[:index+1]),
        np.diff(Y[:index+1])
    ))



def splice_path(path,join_index,next_path):

    return tuple(
        np.concatenate([
            values[:join_index+1],
            next_values[1:]
        ])
        for values,next_values in zip(path,next_path)
    )

# =====================================================
# 横向误差
# =====================================================

def lateral_error(path,pos):

    X,Y,YAW=path

    idx=np.argmin(
        np.hypot(
            X-pos[0],
            Y-pos[1]
        )
    )


    dx=pos[0]-X[idx]
    dy=pos[1]-Y[idx]


    normal=np.array([
        -np.sin(YAW[idx]),
        np.cos(YAW[idx])
    ])


    return np.dot(
        np.array([dx,dy]),
        normal
    )



# =====================================================
# PN制导
# =====================================================

def pn_guidance(pos,psi,aimpoint):
    """恒速质点 PN：输出左正的法向加速度，而不是期望航向。"""
    rel=aimpoint-pos
    range_to_target=np.linalg.norm(rel)
    if range_to_target<DUBINS_EPS:
        return 0.0,0.0,0.0,0.0

    line_of_sight=rel/range_to_target
    velocity=V*np.array([np.cos(psi),np.sin(psi)])
    relative_velocity=-velocity  # 静止目标相对飞机的速度。
    lambda_dot=(
        rel[0]*relative_velocity[1]-rel[1]*relative_velocity[0]
    )/(range_to_target**2)
    closing_speed=max(0.0,-np.dot(line_of_sight,relative_velocity))
    normal_accel=PN_N*closing_speed*lambda_dot
    return normal_accel,lambda_dot,closing_speed,np.arctan2(rel[1],rel[0])



# =====================================================
# 主仿真
# =====================================================


def main():


    pos=START_POS.copy()

    psi=START_PSI


    t=0


    state="APPROACH"

    bomb_params,bomb_fit_summary=load_fitted_bomb_parameters()
    print("已接入全量拟合投弹模型：", BOMB_FIT_SUMMARY)


    W=wind(0)


    candidates=attack_candidates(W)


    best=None


    for name,entry,yaw in candidates:


        path=dubins_plan(

            np.array([
                pos[0],
                pos[1],
                psi
            ]),

            np.array([
                entry[0],
                entry[1],
                yaw
            ])

        )


        if path:
            if best is None or sum(path[1:])<sum(best[3][1:]):
                best=(name,entry,yaw,path)



    if best is None:

        raise Exception(
            "没有满足纵向投放条件的初始 Dubins 路径"
        )



    attack_mode=best[0]

    entry=best[1]

    entry_yaw=best[2]

    current_path=best[3]

    path=sample_dubins(

        np.array([
            pos[0],
            pos[1],
            psi
        ]),

        current_path
    )



    print("============================")
    print("初始规划")
    print("============================")
    print(
        current_path
    )

    # 将首次 Dubins 路径的预计飞行时间三等分；仅在前两个分点重规划。
    initial_eta = sum(current_path[1:]) / V
    replan_times = [
        initial_eta / 3,
        2 * initial_eta / 3
    ]

    print(
        "重规划时刻：",
        [round(float(replan_time), 1) for replan_time in replan_times]
    )


    # 保存规划历史

    dubins_history=[path]

    dubins_attempt_history=[(path,True)]

    # 每次滚动 Dubins 的规划起点（前视连接点）与飞机真实位置分开保存。
    plan_records=[{
        "path": path,
        "accepted": True,
        "time": 0.0,
        "plan_start": np.array([START_POS[0], START_POS[1], START_PSI]),
        "vehicle_pos": START_POS.copy(),
        "mode": attack_mode,
    }]


    entry_history=[entry.copy()]

    entry_yaw_history=[entry_yaw]

    entry_mode_history=[attack_mode]


    wind_history=[wind(0)]

    # 整个进场期间，连续记录风引起的两个入口候选点轨迹。
    entry_wind_time_history=[]
    head_entry_wind_history=[]
    tail_entry_wind_history=[]



    traj=[]

    lateral_error_history=[]
    guidance_mode_history=[]

    time_history=[]


    attack_traj=[]

    attack_heading_history=[]


    replan_index=0


    last_lambda=None


    attack_start=None

    entry_arrival_pose=None
    pre_release_history=[]
    predicted_landing_history=[]
    bomb_time_history=[]
    attack_time_history=[]
    actual_release_position=None
    actual_release_prediction=None
    actual_pre_release_point=None
    actual_longitudinal_lead=None
    actual_release_direction=None
    actual_release_wind=None
    attack_cycle=0
    freeze_start=None
    freeze_origin=None
    freeze_direction=None
    freeze_wind=None
    frozen_pre_release_point=None
    frozen_release_distance=None
    freeze_trigger_distance=None
    freeze_straight_limit=None
    freeze_can_drop=False
    freeze_gate_passed=False
    freeze_gate_reasons=[]
    release_progress=None
    post_release_progress=0.0
    freeze_traj=[]
    return_dubins_history=[]
    branch_tail_history=[]
    return_start_pose=None
    return_goal_position=None
    return_goal_yaw=None
    return_path_arc_lengths=None
    return_path_distance_m=0.0
    return_completed=False



    # =================================================
    # 仿真循环
    # =================================================

    while t<T_sim:



        # ---------------------------------------------
        # 动态重规划
        # ---------------------------------------------

        if (
            state=="APPROACH"
            and
            replan_index<len(replan_times)
            and
            t>=replan_times[replan_index]
        ):


            # 前视点是滚动规划的连接点：保留其前方的原路径，仅替换后续尾段。
            join_index=lookahead_index(path,pos,Lf)
            join=np.array([
                path[0][join_index],
                path[1][join_index],
                path[2][join_index]
            ])

            front_length=path_length_to_index(path,join_index)
            current_total_length=path_length_to_index(
                path,
                len(path[0])-1
            )


            W=wind(t)


            candidates=attack_candidates(W)

            if PLOT_FIRST_REPLAN_DEBUG and replan_index==0:
                plot_first_replan_debug(
                    path,
                    pos,
                    psi,
                    join,
                    candidates,
                    t
                )

            # 比较全部构型，而不是只取每个入口自己的最短构型；这样才能在长度
            # 合理时优先沿用当前 LSL/RSR/... 构型，避免无谓的形态跳变。
            options=[]
            for name,new_entry,new_yaw in candidates:
                end_pose=np.array([new_entry[0],new_entry[1],new_yaw])
                for new_path in dubins_candidates(join,end_pose):
                    score=front_length+sum(new_path[1:])
                    options.append((score,name,new_entry,new_yaw,new_path))

            if options:
                shortest=min(options,key=lambda option: option[0])
                same_config=[
                    option for option in options
                    if option[4][0]==current_path[0]
                ]
                same_best=min(same_config,key=lambda option: option[0]) if same_config else None
                allowed_extra=replan_extra_length_limit(current_total_length)

                # 只要同构型方案本身没有明显加长，就优先它；否则才退回全局最短。
                if (
                    same_best is not None
                    and same_best[0]<=current_total_length+allowed_extra
                ):
                    best=same_best
                    selection_reason="保持构型"
                else:
                    best=shortest
                    selection_reason="全局最短"

                candidate_segment=sample_dubins(
                    join,
                    best[4]
                )

                if best[0]<=current_total_length+allowed_extra:

                    attack_mode=best[1]

                    entry=best[2]

                    entry_yaw=best[3]

                    current_path=best[4]

                    next_segment=candidate_segment

                    # 历史图和引导路径都在同一前视点拼接，避免显示和制导跳变。
                    last_join_index=nearest_index(
                        dubins_history[-1],
                        join[:2]
                    )

                    dubins_history[-1]=tuple(
                        values[:last_join_index+1]
                        for values in dubins_history[-1]
                    )

                    dubins_history.append(next_segment)

                    dubins_attempt_history.append((next_segment,True))
                    plan_records.append({
                        "path": next_segment,
                        "accepted": True,
                        "time": t,
                        "plan_start": join.copy(),
                        "vehicle_pos": pos.copy(),
                        "mode": attack_mode,
                    })

                    path=splice_path(
                        path,
                        join_index,
                        next_segment
                    )

                    entry_history.append(
                        entry.copy()
                    )

                    entry_yaw_history.append(entry_yaw)

                    entry_mode_history.append(attack_mode)

                    wind_history.append(
                        W.copy()
                    )

                    print(
                        "执行重规划：",
                        round(t,1),
                        current_path,
                        f"（{selection_reason}）",
                        "总长度：",round(best[0],1)
                    )

                else:

                    dubins_attempt_history.append(
                        (candidate_segment,False)
                    )
                    plan_records.append({
                        "path": candidate_segment,
                        "accepted": False,
                        "time": t,
                        "plan_start": join.copy(),
                        "vehicle_pos": pos.copy(),
                        "mode": best[1],
                    })

                    print(
                        "保留当前规划：",
                        round(t,1),
                        "额外长度：",round(
                            best[0]-current_total_length,
                            1
                        ),
                        "m；允许：",round(allowed_extra,1),"m"
                    )



            replan_index+=1




        # ---------------------------------------------
        # 状态切换
        # ---------------------------------------------

        if state in ("APPROACH","RETRY_DUBINS") and np.linalg.norm(pos-entry)<10:

            state="PN_ATTACK"
            attack_cycle+=1
            last_lambda=None
            if attack_start is None:
                attack_start=t
            entry_arrival_pose=np.array([pos[0],pos[1],psi])

            print("进入 PN 攻击段：", round(t,2), "s；攻击轮次：", attack_cycle)
            print(
                "到达入口",
                "位置：",np.round(entry_arrival_pose[:2],2),
                "航向(度)：",round(np.rad2deg(entry_arrival_pose[2]),1)
            )



        # ---------------------------------------------
        # 制导
        # ---------------------------------------------

        normal_accel_cmd=None

        if state in ("APPROACH","RETRY_DUBINS","RETURN_DUBINS"):

            guidance_mode=state

            # 连续记录风向变化时的两个入口候选点，而不只记录重规划瞬间。
            current_entries={name: point for name,point,_ in attack_candidates(wind(t))}
            entry_wind_time_history.append(t)
            head_entry_wind_history.append(current_entries["HEAD"].copy())
            tail_entry_wind_history.append(current_entries["TAIL"].copy())

            if state=="RETURN_DUBINS":
                # 返航假设底层航迹跟踪器可精确执行给定 Dubins 曲线；避免前视控制
                # 在路径末端退化为追静止点、受最小转弯半径限制后绕圈。
                psi_cmd=psi
                guidance_lateral_error=0.0
            else:
                goal=lookahead(path,pos,Lf)
                psi_cmd=np.arctan2(
                    goal[1]-pos[1],
                    goal[0]-pos[0]
                )
                guidance_lateral_error=lateral_error(path,pos)

        elif state=="PN_ATTACK":

            guidance_mode="PN_ATTACK"

            current_wind=wind(t)
            pre_release_point,predicted_landing,drop_result,longitudinal_lead,target_direction=(
                calculate_longitudinal_drop_prediction(pos,current_wind,bomb_params)
            )

            # PN 仅承担横向制导：瞄准真实目标，不使用提前量虚拟点。
            normal_accel_cmd,lambda_dot,closing_speed,last_lambda=pn_guidance(
                pos,psi,TARGET
            )

            # 米制的视线横向误差；视线目标为真实目标（PN 虚拟视线）。
            guidance_lateral_error=np.linalg.norm(TARGET-pos)*np.sin(
                angle_diff(last_lambda,psi)
            )

            attack_traj.append(pos.copy())
            attack_heading_history.append(psi)
            pre_release_history.append(pre_release_point)
            predicted_landing_history.append(predicted_landing)
            bomb_time_history.append(drop_result.flight_time_s)
            attack_time_history.append(t)

            # 进入“提前量 + 余量”的近距离窗后，只有航向已基本对准目标才冻结。
            # 否则继续 PN，避免冻结后还在明显转弯、而弹道却按直飞速度计算。
            target_range=np.linalg.norm(TARGET-pos)
            planned_freeze_distance=freeze_distance_from_lead(longitudinal_lead)
            heading_alignment=abs(angle_diff(
                np.arctan2(target_direction[1],target_direction[0]), psi
            ))
            if (
                target_range<=planned_freeze_distance
                and heading_alignment<=np.deg2rad(FREEZE_ALIGNMENT_TOLERANCE_DEG)
            ):
                freeze_start=t
                freeze_origin=pos.copy()
                freeze_direction=target_direction.copy()
                freeze_wind=current_wind.copy()
                freeze_trigger_distance=planned_freeze_distance
                frozen_pre_release_point=pre_release_point.copy()
                frozen_release_distance=float(np.dot(
                    frozen_pre_release_point-freeze_origin,freeze_direction
                ))
                freeze_gate_passed,freeze_gate_reasons=model_validity_gate(current_wind)
                freeze_can_drop=(
                    0.0<=frozen_release_distance<=MAX_FREEZE_STRAIGHT_DISTANCE
                    and freeze_gate_passed
                )
                freeze_straight_limit=(
                    frozen_release_distance+POST_RELEASE_STRAIGHT_DISTANCE
                    if freeze_can_drop else NO_DROP_STRAIGHT_DISTANCE
                )
                freeze_straight_limit=max(0.0,freeze_straight_limit)
                freeze_traj.append(pos.copy())
                state="FREEZE_STRAIGHT"
                psi_cmd=np.arctan2(freeze_direction[1],freeze_direction[0])

                # 同时绘制“可投放”和“不可投放”两种尾迹，便于比较。
                drop_straight=max(0.0,frozen_release_distance)+POST_RELEASE_STRAIGHT_DISTANCE
                drop_branch=build_tail_branch(
                    freeze_origin,freeze_direction,drop_straight,START_POS,START_PSI
                )
                no_drop_branch=build_tail_branch(
                    freeze_origin,freeze_direction,NO_DROP_STRAIGHT_DISTANCE,entry,entry_yaw
                )
                branch_tail_history=[
                    ("可投放：直飞后返起点",drop_branch,"tab:green","--"),
                    ("不可投放：直飞后重攻",no_drop_branch,"tab:orange",":"),
                ]
                print(
                    "冻结纵向投放解：",
                    "提前量：",round(longitudinal_lead,2),"m，",
                    "冻结距离：",round(freeze_trigger_distance,2),"m，",
                    "预释放距离：",round(frozen_release_distance,2),"m，",
                    "可投放：",freeze_can_drop
                )
                if not freeze_gate_passed:
                    print("投放门控阻止：", "；".join(freeze_gate_reasons))

        elif state=="FREEZE_STRAIGHT":
            guidance_mode="FREEZE_STRAIGHT"
            psi_cmd=np.arctan2(freeze_direction[1],freeze_direction[0])
            left_normal=np.array([-freeze_direction[1],freeze_direction[0]])
            guidance_lateral_error=float(np.dot(pos-freeze_origin,left_normal))
            freeze_traj.append(pos.copy())

        else:
            raise RuntimeError(f"未知飞行模式：{state}")



        # ---------------------------------------------
        # 航向更新
        # ---------------------------------------------


        if state=="RETURN_DUBINS":
            # 返航位置与航向在下方沿已规划的 Dubins 弧长推进。
            pass
        elif normal_accel_cmd is not None:
            # PN 段的离散质点动力学：a_n = V * psi_dot。
            actual_normal_accel=np.clip(
                normal_accel_cmd,
                -MAX_NORMAL_ACCEL_MPS2,
                MAX_NORMAL_ACCEL_MPS2,
            )
            psi+=actual_normal_accel/V*dt
        else:
            dpsi=angle_diff(
                psi_cmd,
                psi
            )
            psi+=np.clip(
                dpsi,
                -V/R_turn*dt,
                V/R_turn*dt
            )

        # 保持航向角有界，避免多轮返航后仅显示值累积到数百/数千度。
        psi=angle_diff(psi,0.0)



        # ---------------------------------------------
        # 飞行
        # ---------------------------------------------


        if state=="RETURN_DUBINS":
            return_path_distance_m=min(
                return_path_distance_m+V*dt,return_path_arc_lengths[-1]
            )
            return_pose=interpolate_sampled_path(
                path,return_path_arc_lengths,return_path_distance_m
            )
            pos=return_pose[:2]
            psi=return_pose[2]
        else:
            vel=np.array([

                V*np.cos(psi),

                V*np.sin(psi)

            ])


            pos+=vel*dt



        traj.append(
            pos.copy()
        )


        lateral_error_history.append(guidance_lateral_error)
        guidance_mode_history.append(guidance_mode)


        time_history.append(t)



        # 冻结段：按已冻结的预释放点直飞，投放后继续直飞，再进入返航 Dubins。
        if state=="FREEZE_STRAIGHT":
            progress=float(np.dot(pos-freeze_origin,freeze_direction))

            if (
                freeze_can_drop
                and actual_release_position is None
                and progress>=frozen_release_distance
            ):
                actual_release_direction=np.array([np.cos(psi),np.sin(psi)])
                actual_release_wind=wind(t)
                release_landing,release_result=calculate_drop_for_direction(
                    pos,actual_release_direction,actual_release_wind,bomb_params
                )
                actual_release_position=pos.copy()
                actual_release_prediction=release_result
                actual_pre_release_point=frozen_pre_release_point.copy()
                actual_longitudinal_lead=float(np.dot(
                    release_landing-pos,actual_release_direction
                ))
                predicted_impact=release_landing
                release_progress=progress

                print("执行冻结投放：", round(t,2), "s")
                print("冻结预释放点：", np.round(actual_pre_release_point,2))

            # 投放后再直飞一段，再返回入口；未能投放则直飞后开启新 Dubins 轮次。
            finish_drop_run=(
                actual_release_position is not None
                and progress>=release_progress+POST_RELEASE_STRAIGHT_DISTANCE
            )
            finish_no_drop=(
                not freeze_can_drop and progress>=freeze_straight_limit
            )
            if finish_drop_run or finish_no_drop:
                # 重投才回到攻击入口；成功投放（或耗尽重投次数）则直接返航起点。
                retry_attack=(finish_no_drop and attack_cycle<MAX_ATTACK_CYCLES)
                if retry_attack:
                    return_goal_position=entry.copy()
                    return_goal_yaw=entry_yaw
                    follow_name="未投放的新 Dubins 攻击轮次"
                else:
                    return_goal_position=START_POS.copy()
                    return_goal_yaw=START_PSI
                    follow_name="投放后返航起点" if finish_drop_run else "未投放后返航起点"

                # 返航从“真实直飞段的实际末端”起算，不复用冻结时的理论末端。
                # 这样路径、状态机与右侧返航图严格共用同一个初始位姿。
                return_start_pose=np.array([pos[0],pos[1],psi])
                if finish_drop_run:
                    print(
                        "投放后直飞：",round(progress-release_progress,2),"m；",
                        "返航规划起点：",np.round(return_start_pose[:2],2)
                    )
                follow_path=dubins_plan(
                    return_start_pose,
                    np.array([
                        return_goal_position[0],return_goal_position[1],return_goal_yaw
                    ])
                )
                if follow_path is None:
                    raise RuntimeError("冻结段结束后无法生成返回入口的 Dubins 路径")
                path=sample_dubins(return_start_pose,follow_path)
                return_path_arc_lengths=np.concatenate((
                    [0.0],np.cumsum(np.hypot(np.diff(path[0]),np.diff(path[1])))
                ))
                return_path_distance_m=0.0
                return_dubins_history.append((
                    path,
                    follow_name
                ))
                if retry_attack:
                    state="RETRY_DUBINS"
                    print("未满足投放条件，进入新的 Dubins 攻击轮次。")
                else:
                    state="RETURN_DUBINS"
                    print("冻结段结束，进入返航起点的 Dubins。")

        # 返航抵达起点后结束；重试路径抵达入口会在下一循环重新进入 PN 段。
        if (
            state=="RETURN_DUBINS"
            and return_goal_position is not None
            and np.linalg.norm(pos-return_goal_position)<RETURN_ARRIVAL_RADIUS_M
        ):
            print("已返回起点，仿真结束。")
            return_completed=True
            break



        t+=dt

    if (
        state=="RETURN_DUBINS"
        and return_goal_position is not None
        and not return_completed
    ):
        print(
            "返航在仿真上限前未完成：",
            "距离起点：",round(float(np.linalg.norm(pos-return_goal_position)),2),"m，",
            "路径进度：",f"{return_path_distance_m:.1f}/{return_path_arc_lengths[-1]:.1f} m"
        )

    traj=np.array(traj)
    attack_traj=np.array(attack_traj)
    attack_heading_history=np.array(attack_heading_history)
    pre_release_history=np.array(pre_release_history)
    predicted_landing_history=np.array(predicted_landing_history)
    entries=np.array(entry_history)

    # =================================================
    # 结果
    # =================================================
    print("\n============================")
    print("入口规划历史")
    print("============================")
    for i,e in enumerate(entry_history):
        W=wind_history[i]
        print(
            f"规划{i+1}", entry_mode_history[i],
            "入口：", np.round(e,2),
            "入口航向(度)：", round(np.rad2deg(entry_yaw_history[i]),1),
            "风速：", round(np.linalg.norm(W),2),
            "风向(度)：", round(np.rad2deg(np.arctan2(W[1],W[0])),1)
        )

    if actual_release_prediction is not None:
        predicted_impact=np.array([
            actual_release_prediction.landing_x_m,
            actual_release_prediction.landing_y_m,
        ])
        impact_error=predicted_impact-TARGET
        impact_left_normal=np.array([
            -actual_release_direction[1],actual_release_direction[0]
        ])
        impact_longitudinal_error=float(np.dot(
            impact_error,actual_release_direction
        ))
        impact_lateral_error=float(np.dot(impact_error,impact_left_normal))
        print("\n============================")
        print("模拟落点误差")
        print("============================")
        print("投放点：", np.round(actual_release_position,2))
        print("模拟落点：", np.round(predicted_impact,2))
        print("纵向误差（沿投放航向，正=落点偏前）：", round(impact_longitudinal_error,2), "m")
        print("横向误差（正=航向左侧）：", round(impact_lateral_error,2), "m")
    else:
        predicted_impact=(
            predicted_landing_history[-1]
            if len(predicted_landing_history)>0 else np.array([np.nan,np.nan])
        )
        impact_longitudinal_error=np.nan
        impact_lateral_error=np.nan
        if freeze_gate_reasons:
            print("\n投放门控阻止：", "；".join(freeze_gate_reasons))
        else:
            print("\n未达到纵向提前量投放条件")

    # =================================================
    # 图1 轨迹与投放展示
    # =================================================
    # 左图仅展示进场、攻击和投放，不让返航大回路掩盖核心制导过程；右图单独
    # 展示真实直飞末端到入口的返航 Dubins，并以实际末端位姿为共同起点。
    figure=plt.figure(figsize=(20.0,7.2),constrained_layout=True)
    grid=figure.add_gridspec(nrows=1,ncols=2,width_ratios=[4.85,1.45])
    axis=figure.add_subplot(grid[0,0])
    tail_axis=figure.add_subplot(grid[0,1])

    theta=np.linspace(0,2*np.pi,300)
    axis.plot(
        TARGET[0]+R_attack*np.cos(theta), TARGET[1]+R_attack*np.sin(theta),
        "--", color="0.35", linewidth=1.0, zorder=0
    )
    axis.text(TARGET[0]+R_attack*0.72,TARGET[1]+R_attack*0.72,"攻击圆",
              color="0.35",fontsize=9,ha="center")

    plan_colors=["tab:blue","tab:orange","tab:green","tab:red"]
    # 规划起点与飞机位置很接近时，使用互不遮挡的固定偏移；文字仍通过 xy
    # 锚定到对应的真实坐标，而不是漂浮在路径附近。
    plan_label_offsets=[(8,18),(8,11),(8,11),(-42,11)]
    for i,record in enumerate(plan_records):
        color=plan_colors[i%len(plan_colors)]
        axis.plot(
            record["path"][0],record["path"][1],
            linestyle="--" if record["accepted"] else ":",
            color=color,alpha=0.70 if record["accepted"] else 0.42,
            linewidth=1.35,zorder=1
        )
        plan_start=record["plan_start"]
        vehicle_pos=record["vehicle_pos"]
        axis.scatter(plan_start[0],plan_start[1],marker="^",s=56,color=color,zorder=6)
        axis.scatter(vehicle_pos[0],vehicle_pos[1],marker="o",s=38,facecolors="white",edgecolors=color,linewidths=1.35,zorder=6)
        axis.annotate(
            f"规划 {i+1}",xy=plan_start[:2],xytext=plan_label_offsets[i%len(plan_label_offsets)],
            textcoords="offset points",color=color,fontsize=8.5,weight="bold",
            arrowprops={"arrowstyle":"-","color":color,"alpha":0.55,"lw":0.7},
        )
        if i>0:
            axis.plot([vehicle_pos[0],plan_start[0]],[vehicle_pos[1],plan_start[1]],
                      ":",color=color,alpha=0.55,linewidth=0.9,zorder=1)

    # 实际轨迹按模式拆开画，规划虚线与真实飞行不再互相覆盖。
    modes=np.array(guidance_mode_history)
    flight_positions=np.vstack((START_POS,traj)) if len(traj)>0 else np.array([START_POS])
    plotted_positions=flight_positions[1:]
    mode_style={
        "APPROACH":("#1f4e79",2.25,"动态 Dubins 实飞"),
        "RETRY_DUBINS":("#1f4e79",2.25,"新的 Dubins 轮次"),
        "PN_ATTACK":("tab:purple",1.45,"PN 横向制导"),
        "FREEZE_STRAIGHT":("tab:cyan",1.65,"冻结后直飞"),
    }
    for mode,(color,width,label) in mode_style.items():
        mask=modes==mode
        if np.any(mask):
            segment=np.where(mask[:,None],plotted_positions,np.nan)
            axis.plot(segment[:,0],segment[:,1],color=color,linewidth=width,zorder=4)

    # “实际进场”和“冻结直飞”由线型和颜色在图注中表达，不再加路径内文字，
    # 避免与规划起点、投放点等关键标签重叠。
    if len(attack_traj)>0:
        axis.scatter(attack_traj[0,0],attack_traj[0,1],color="tab:purple",marker="o",s=52,zorder=6)
        arrow_count=min(4,len(attack_traj))
        arrow_indices=np.linspace(0,len(attack_traj)-1,arrow_count,dtype=int)
        axis.quiver(
            attack_traj[arrow_indices,0],attack_traj[arrow_indices,1],
            np.cos(attack_heading_history[arrow_indices]),np.sin(attack_heading_history[arrow_indices]),
            angles="xy",scale_units="xy",scale=0.13,color="tab:purple",width=0.0020,zorder=6
        )

    if len(pre_release_history)>1:
        axis.plot(pre_release_history[:,0],pre_release_history[:,1],":",color="tab:pink",alpha=0.78,linewidth=1.15,zorder=2)
        axis.plot(predicted_landing_history[:,0],predicted_landing_history[:,1],":",color="0.45",alpha=0.65,linewidth=1.0,zorder=2)

    entry_yaws=np.array(entry_yaw_history)
    axis.scatter(entries[:,0],entries[:,1],color="tab:brown",s=26,zorder=5)
    axis.quiver(entries[:,0],entries[:,1],np.cos(entry_yaws),np.sin(entry_yaws),
                color="tab:brown",scale=13,width=0.0028,zorder=5)

    if entry_arrival_pose is not None:
        axis.scatter(entry_arrival_pose[0],entry_arrival_pose[1],color="tab:purple",marker="D",s=55,zorder=6)
        axis.annotate("攻击入口 / PN 开始",xy=entry_arrival_pose[:2],xytext=(14,17),textcoords="offset points",
                      fontsize=8.5,arrowprops={"arrowstyle":"-","color":"0.35","alpha":0.65,"lw":0.7})

    if actual_release_position is not None:
        axis.scatter(actual_pre_release_point[0],actual_pre_release_point[1],color="tab:pink",marker="P",s=85,zorder=7)
        axis.scatter(actual_release_position[0],actual_release_position[1],color="tab:pink",marker="s",s=76,zorder=7)
        axis.scatter(predicted_impact[0],predicted_impact[1],color="tab:red",marker="X",s=90,zorder=7)
        axis.plot([actual_release_position[0],predicted_impact[0]],[actual_release_position[1],predicted_impact[1]],"--",color="tab:pink",linewidth=1.1)
        axis.annotate("投放点",xy=actual_release_position,xytext=(-48,16),textcoords="offset points",
                      fontsize=8.5,color="tab:pink",
                      arrowprops={"arrowstyle":"-","color":"tab:pink","alpha":0.7,"lw":0.7})
        axis.annotate("模拟落点",xy=predicted_impact,xytext=(18,-28),textcoords="offset points",
                      fontsize=8.5,color="tab:red",
                      arrowprops={"arrowstyle":"-","color":"tab:red","alpha":0.7,"lw":0.7})

    axis.scatter(TARGET[0],TARGET[1],marker="*",s=190,color="tab:blue",zorder=8)
    axis.annotate("目标",xy=TARGET,xytext=(30,24),textcoords="offset points",fontsize=9,color="tab:blue",
                  arrowprops={"arrowstyle":"-","color":"tab:blue","alpha":0.65,"lw":0.7})
    axis.scatter(START_POS[0],START_POS[1],color="tab:orange",s=58,zorder=8)
    axis.annotate("起点",xy=START_POS,xytext=(9,-24),textcoords="offset points",fontsize=8.5,color="tab:orange",
                  arrowprops={"arrowstyle":"-","color":"tab:orange","alpha":0.6,"lw":0.7})

    # 水平轴有意拉长，方便后续在图上补充过程标注；返航范围不参与此图定界。
    axis.set_aspect(0.62,adjustable="box")
    axis.set_xlim(min(-75,axis.get_xlim()[0]-12),max(175,axis.get_xlim()[1]+12))
    axis.set_ylim(min(-35,axis.get_ylim()[0]-10),max(165,axis.get_ylim()[1]+10))
    axis.set_xlabel("东向距离（m）")
    axis.set_ylabel("北向距离（m）")
    axis.set_title("滚动 Dubins 规划、PN 横向制导与冻结投放",pad=10)
    axis.grid(alpha=0.28)
    axis.text(
        0.02,0.025,"虚线：各次 Dubins 规划   △：前视规划起点   ○：重规划时飞机位置",
        transform=axis.transAxes,fontsize=8.5,color="0.32",
        bbox={"facecolor":"white","alpha":0.78,"edgecolor":"none","pad":2.5}
    )
    if actual_release_wind is not None:
        x_low,x_high=axis.get_xlim()
        y_low,y_high=axis.get_ylim()
        wind_origin=np.array([
            x_low+0.10*(x_high-x_low),
            y_high-0.34*(y_high-y_low),
        ])
        axis.quiver(
            wind_origin[0],wind_origin[1],actual_release_wind[0],actual_release_wind[1],
            angles="xy",scale_units="xy",scale=0.14,color="tab:cyan",width=0.004,
            headwidth=4.5,headlength=6.0,headaxislength=5.0,zorder=8,
        )
        axis.annotate("投放风（去向）",xy=wind_origin,xytext=(0,-14),
                      textcoords="offset points",fontsize=8.5,color="tab:cyan")

    # 右图：虚线是由真实直飞末端生成的返航规划，实线是该规划的实际跟踪结果。
    freeze_mask=modes=="FREEZE_STRAIGHT"
    return_mask=modes=="RETURN_DUBINS"
    if freeze_origin is not None:
        actual_freeze=np.vstack((freeze_origin,plotted_positions[freeze_mask]))
        tail_axis.plot(actual_freeze[:,0],actual_freeze[:,1],color="tab:cyan",linewidth=1.8,label="实际冻结直飞")
        tail_axis.scatter(freeze_origin[0],freeze_origin[1],color="tab:cyan",s=34,zorder=5,label="冻结起点")
    # 无论本次实际是否投放，都画出两种冻结后决策的完整假设尾迹：
    # 成功投放返起点；未投放则回攻击入口，准备下一轮 PN。
    for branch_name,branch,color,style in branch_tail_history:
        straight_segment,branch_dubins=branch
        tail_axis.plot(straight_segment[0],straight_segment[1],linestyle=style,color=color,
                       linewidth=1.3,alpha=0.75,label=branch_name)
        if branch_dubins is not None:
            tail_axis.plot(branch_dubins[0],branch_dubins[1],linestyle=style,color=color,
                           linewidth=1.15,alpha=0.75)
    if len(return_dubins_history)>0:
        return_plan,_=return_dubins_history[-1]
        tail_axis.plot(return_plan[0],return_plan[1],"--",color="0.42",linewidth=1.1,label="返航 Dubins 规划")
    if np.any(return_mask):
        actual_return=plotted_positions[return_mask]
        tail_axis.plot(actual_return[:,0],actual_return[:,1],color="#7f7f2a",linewidth=2.0,label="实际返航")
    if return_start_pose is not None:
        tail_axis.scatter(return_start_pose[0],return_start_pose[1],marker="s",s=48,
                          color="#7f7f2a",zorder=6,label="返航规划起点")
    if actual_release_position is not None:
        tail_axis.scatter(actual_release_position[0],actual_release_position[1],marker="P",s=62,
                          color="tab:pink",zorder=6,label="投放点")
    tail_axis.scatter(TARGET[0],TARGET[1],marker="*",s=95,color="tab:blue",zorder=6,label="目标")
    if return_goal_position is not None:
        tail_axis.scatter(return_goal_position[0],return_goal_position[1],marker="D",s=43,
                          color="tab:brown",zorder=6,label="返航起点")
    tail_axis.set_title("投放后直飞与返航",fontsize=11)
    tail_axis.set_aspect("equal",adjustable="box")
    tail_axis.set_xlabel("东向（m）",fontsize=8)
    tail_axis.set_ylabel("北向（m）",fontsize=8)
    tail_axis.tick_params(labelsize=8)
    tail_axis.grid(alpha=0.28)
    tail_axis.legend(fontsize=6.7,loc="upper right",frameon=True,framealpha=0.86,
                     handlelength=1.7,labelspacing=0.35)

    drop_wind_text=""
    if actual_release_wind is not None:
        drop_wind_speed=float(np.linalg.norm(actual_release_wind))
        drop_wind_direction=np.rad2deg(np.arctan2(
            actual_release_wind[1],actual_release_wind[0]
        ))%360.0
        drop_wind_text=(
            f"\n投放风：{drop_wind_speed:.2f} m/s，"
            f"去向 {drop_wind_direction:.1f}°"
        )

    result_text=(
        f"模拟落点误差\n"
        f"纵向：{impact_longitudinal_error:.2f} m\n"
        f"横向：{impact_lateral_error:.2f} m\n"
        f"冻结距离：{freeze_trigger_distance:.2f} m\n"
        f"提前量：{actual_longitudinal_lead:.2f} m"
        f"{drop_wind_text}"
        if actual_longitudinal_lead is not None else (
            "投放门控阻止" if freeze_gate_reasons else "未达到投放条件"
        )
    )
    axis.text(0.02,0.98,result_text,transform=axis.transAxes,va="top",fontsize=10.5,
              bbox={"facecolor":"white","alpha":0.90,"edgecolor":"0.65","pad":5})

    if SAVE_FIGURES:
        figure.savefig(TRAJECTORY_FIGURE,dpi=180)

    # =================================================
    # 图2 横向误差
    # =================================================
    error_figure,error_axis=plt.subplots(figsize=(12,4.8))
    times=np.array(time_history)
    errors=np.array(lateral_error_history)
    modes=np.array(guidance_mode_history)
    if attack_start is None:
        error_axis.plot(times,errors,color="tab:blue",label="动态 Dubins 路径横向误差")
    else:
        # 返航段不属于本次攻击制导评估：曲线在冻结直飞结束时收束，右半段
        # 不再混入无关的返航 Dubins 横向误差。
        display_mask=modes!="RETURN_DUBINS"
        times=times[display_mask]
        errors=errors[display_mask]
        modes=modes[display_mask]
        dubins_mask=np.isin(modes,["APPROACH","RETRY_DUBINS"])
        pn_mask=modes=="PN_ATTACK"
        freeze_mask=modes=="FREEZE_STRAIGHT"
        error_axis.plot(times,np.where(dubins_mask,errors,np.nan),color="tab:blue",linewidth=1.6,label="动态 Dubins 路径横向误差")
        error_axis.plot(times,np.where(pn_mask,errors,np.nan),color="tab:purple",linewidth=1.6,label="PN 对目标视线横向误差")
        error_axis.plot(times,np.where(freeze_mask,errors,np.nan),color="tab:cyan",linewidth=1.4,label="冻结直飞段横向误差")
        error_axis.axvline(attack_start,color="tab:purple",linestyle="--",label="PN 开始")
    error_axis.axhline(0,color="black",linewidth=0.8)
    error_axis.set_xlabel("时间（s）")
    error_axis.set_ylabel("横向误差（m）")
    error_axis.set_title("进场路径与 PN 目标视线横向误差")
    error_axis.grid(alpha=0.35)
    error_axis.legend()
    error_figure.tight_layout()
    if SAVE_FIGURES:
        error_figure.savefig(ERROR_FIGURE,dpi=180)
    plt.show()



if __name__=="__main__":

    main()
