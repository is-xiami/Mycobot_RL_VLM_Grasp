# myCobot 280 M5 强化学习抓取（MuJoCo + PPO）

第三个项目：在已有「多模态抓取感知链路」之上，**用强化学习策略替代 MoveIt/IK 的轨迹执行环节**。
输入目标 6-DoF 抓取位姿与机械臂实时状态，策略自己输出连续动作，学会接近、姿态调整、
夹爪闭合与物体抬升。

```
目标抓取位姿（复用几何 6-DoF 检测）+ 机械臂状态
        │
        ▼
   PPO 策略（MLP，33 维观测 -> 7 维连续动作）
        │  Δ位置 / Δ姿态 / 夹爪开合
        ▼
   分段 IK 与位置伺服 -> MuJoCo 推进 32 ms（默认配置）
        │
        ▼
   复合奖励：接近 + 姿态对齐 + 闭合 + 抬升 - 碰撞 - 时间
```

## 复现对象

| 项 | 内容 |
| --- | --- |
| PPO 算法 | **stable-baselines3 官方 PPO**（`sb3.PPO`），损失函数、GAE、裁剪比例均未改动（[stable-baselines3](https://github.com/DLR-RM/stable-baselines3)） |
| 环境设计 | 参考 **niryo_gym**（MuJoCo + gymnasium 的 6 轴臂抓取环境，思想源自 gymnasium-robotics 的 Fetch 系列：6 轴臂 + 平行夹爪 + 目标位姿，观测含关节状态/末端位姿/目标位姿/夹爪状态，[项目页](https://philipp.altmann.cc/projects/niryo-gym/)） |
| 与本项目的关系 | niryo_gym 用 Niryo 机械臂与它自己的奖励设计；这里换成 myCobot 280 M5 的 MJCF 场景、复用上一个项目的几何抓取检测生成目标位姿，并按"接近 → 姿态 → 闭合 → 抬升"重新设计奖励与终止条件 |
| 训练路线 | 先用脚本策略采示教做**行为克隆**（把完整动作先跑通），再尝试 **PPO** 端到端与 BC→PPO 微调；三条路线的实测对比见「结果」 |

## 核心工作

### 1. 强化学习环境

- MuJoCo 里加载上一个项目的 `mycobot_scene.xml`：myCobot 280 M5 + 自适应两指夹爪 + 桌面 + 三个 30 mm 方块 + 一个 Ø36 mm 苹果；
- 每次 reset 先复位到待机位姿，再在与 VLM 共用的 60 × 50 cm 桌面场景中采样。默认物体中心范围为世界系 X 14.5–22 cm、Y −8–8 cm，偏航 ±12°，物体水平外接圆至少间隔 15 mm。目标须通过预抓取、抓取和抬升逆解。固定种子可复现首个观测。新布局的示教和行为克隆结果见 [本地基线](docs/baseline.md)。
- 默认一个决策步包含三段阻尼最小二乘 IK，两段各推进 3 个物理步，末段再推进 10 步，共 32 ms 仿真时间。
- episode 上限 150 个决策步，约 4.8 s 仿真时间。

### 2. 状态空间与动作空间

观测 33 维：

| 范围 | 内容 |
| --- | --- |
| `[0:6]` | 六个臂关节角 |
| `[6:12]` | 六个臂关节角速度 |
| `[12:15]` | TCP 世界位置 |
| `[15:19]` | TCP 姿态四元数 (w,x,y,z) |
| `[19:22]` | 目标 - TCP 的相对位置 |
| `[22:25]` | 目标 - TCP 的相对姿态（轴角） |
| `[25:28]` | 目标 TCP 世界位置 |
| `[28:32]` | 目标 TCP 姿态四元数 |
| `[32]` | 夹爪关节角 |

动作 7 维连续量，各维 [-1,1]：

| 范围 | 内容 | 缩放 |
| --- | --- | --- |
| `[0:3]` | 末端位置增量（世界系） | × 2 cm |
| `[3:6]` | 末端姿态增量（世界系轴角） | × 0.15 rad |
| `[6]` | 夹爪指令：-1 全开，+1 全闭 | 线性映射到张开/闭合关节角 |

目标 6-DoF 抓取位姿**复用上一个项目的几何抓取检测器**（`GeometricGraspDetector`：5° 角度扫描取最小投影宽度、
高度以桌面为底面取中点、近圆形用外接圆估开口）。训练时优先用固定第三视角深度图，以物体真值中心为球心裁剪出
单物体点云替代 VLM 掩码 + SAM，检测逻辑与真实流水线完全一致；接真感知时只需换掉这一步。

### 3. 奖励函数

| 项 | 定义 | 权重 |
| --- | --- | --- |
| 接近 | `(上个距离 - 当前距离) × w` | 10.0 |
| 姿态 | `(上个姿态误差 - 当前误差) × w`（弧度） | 1.0 |
| 闭合 | 夹爪指令 > 0.6 且距目标 < 2 cm，给一次 | +2.0 |
| 抬升 | 物体 z 增量 × w（连续） | 100.0 |
| 成功 | 抬升 > 30 mm，终止 episode | +20.0 |
| 碰撞 | 夹爪/臂与桌面接触（底座、物体除外；末端距目标 3 cm 内的正常贴桌不计） | -0.3 / 次（每步最多 3 次） |
| 安全 | TCP 低于桌面 + 4 mm | -1.0 |
| 时间/动作 | 每步固定 + 动作幅度平方 | -0.005 / -0.01 |

## 目录结构

```
rl_grasp_ws/
├── requirements.txt
└── src/
    ├── mycobot_rl_grasp/            # 本项目主体
    │   ├── mycobot_rl_grasp/
    │   │   ├── env/mujoco_env.py    # MuJoCo 封装（模型、步进、相机、物体位姿）
    │   │   ├── env/grasp_env.py     # Gymnasium 环境：观测/动作/奖励/终止
    │   │   ├── target.py            # 目标 6-DoF 抓取位姿（复用几何检测）
    │   │   ├── grasp/geom_grasp.py  # 几何抓取检测器（从 vlm_grasp_ws 复制）
    │   │   ├── pointcloud.py        # 反投影/去桌面/降采样
    │   │   ├── control/ik.py        # 阻尼最小二乘 IK（从 vlm_grasp_ws 复制）
    │   │   ├── train.py             # PPO 训练
    │   │   └── evaluate.py          # 评估
    │   ├── configs/rl.yaml          # 场景/环境/奖励/PPO 参数
    │   ├── assets/                  # MJCF 与 STL（从 vlm_grasp_ws 复制）
    │   ├── tools/                   # build_mjcf / convert_meshes / smoke_test / scripted_baseline
    │   └── work/                    # 训练日志、模型（不入库）
    └── robot_arm/                   # 模型来源：URDF/xacro、DAE 网格、相机参数
```

## 安装

```bash
conda create -n rl_grasp python=3.10 -y
conda activate rl_grasp
pip install -r requirements.txt
```

无显示器/WSL2 环境务必 `export MUJOCO_GL=egl`。

## 用法

空载位姿与夹爪开度的七维 BC 入口是 `src/mycobot_rl_grasp/tools/reach_pose.py`。可达目标和示教在 `data/reach_pose_v1/`，检查点在 `models/reach_pose_v1/`，图表在 `images/reach_pose_v1/`。[到位与开度实验](docs/reach_pose.md)

从空载检查点继续训练夹取与抬升，用 `src/mycobot_rl_grasp/tools/grasp_lift.py`。实验同时保存示教、模型、训练曲线和关键帧。[抓起课程与奖励对照](docs/grasp_lift.md)

完整抓放入口在 `src/mycobot_rl_grasp/tools/pick_place.py`。它使用独立的 20 Hz 六轴关节目标增量接口，按阶段控制夹爪。示教从预抓取一直记录到落区、撤离和回观察位。详见 [完整抓放实验](docs/pick_place.md)。

```bash
cd src/mycobot_rl_grasp
export MUJOCO_GL=egl

# 自检：观测/动作空间、目标位姿生成、随机策略 rollout、吞吐
python tools/smoke_test.py

# 脚本化基线：比例控制完成"预抓取 -> 下降 -> 闭合 -> 抬升"（实测 12/12 成功）
python tools/scripted_baseline.py --episodes 12

# 采示教数据（脚本策略约 80 步/集，全部成功）
python tools/collect_demos.py --episodes 60 --out work/demos.npz

# 训练：默认只做行为克隆（BC），保存 work/ppo_grasp.zip + work/vecnormalize.pkl
python -m mycobot_rl_grasp.train

# 在 BC 基础上做 PPO 微调（当前会退化，见「结果」）
python -m mycobot_rl_grasp.train --timesteps 20000 --save work/ppo_finetune.zip

# 评估（默认 10 集）
python -m mycobot_rl_grasp.evaluate --episodes 20 --model work/ppo_grasp.zip

# 训练曲线
tensorboard --logdir work/tb
```

`configs/rl.yaml` 里 `train.bc_only: true` 表示默认只做 BC；传 `--timesteps` 才会继续 PPO 微调。
训练使用 `VecNormalize`（观测/奖励归一化），评估会自动读取配套的 `work/vecnormalize.pkl`，
两者必须成对使用。

所有参数在 `configs/rl.yaml`：`env.*`（步数、动作缩放）、`reward.*`（奖励权重）、
`train.*`（PPO 超参与网络宽度）、`target.*`（抓哪个物体、随机化幅度）。

## 结果

本机 CPU（16 核，无 GPU），仿真，评估均为确定性策略、随机物体位置（±8 mm）与偏航（±20°）：

| 策略 | 训练方式 | 成功率 | 平均抬升 | 平均步数 |
| --- | --- | --- | --- | --- |
| 脚本化基线（比例控制） | 无学习 | **12/12** | 28.6 mm | 74 |
| **行为克隆（BC）** | 60 集脚本示教，40 epoch，损失 0.0007 | **20/20** | 26.4 mm | 80 |
| PPO 从零训练（修复环境后） | 40k 步 | 0/20 | 0 mm | 150 |
| BC + PPO 微调 | 5k~25k 步，lr 5e-5~1e-4，冻结归一化 | 0/20 | ≈0 mm | 150 |

结论：

- **完整动作已跑通**：BC 策略从待机位出发，依次完成接近、姿态对齐、下降、夹爪闭合、抬升，
  平均 80 步（1.6 s 仿真时间）把方块抬到 26 mm，20 集全成功；
- **PPO 端到端训练还没学会**：在 CPU 预算（40k 步）内只学到"接近 + 对齐"，且容易停在
  "到抓取位但不闭合/不抬升"的局部最优；BC 之后再用 PPO 微调会把这个行为破坏掉；
- 脚本基线说明环境本身是**可解**的（同样的动作接口、同样的物理，100% 成功）。

## 环境修复记录（这些 bug 不修，任何策略都学不会）

1. **待机姿态与抓取轴差 90°**：几何检测器给出的抓取位姿要求腕部偏航 +90°，而待机位姿的
   夹爪闭合轴与之垂直。实测腕部旋转约 0.6 rad/s，转 90° 要 ~75 步，episode 预算几乎被吃光。
   按"待机位姿绕 z 转 90°"重新解 IK 得到新 `home_qpos`（`[0.616, 0.597, -1.517, -0.651, 0.006, 0.615]`），
   脚本成功率从 3/12 直接升到 12/12。
2. **目标位姿可能 IK 不可达**：随机偏航后部分抓取位姿超出腕关节限位，这类 episode 无论策略多好
   都抓不到。reset 时先用 IK 验证可达性，不可达就重新随机（`env.reset_reachability_tries`）。
3. **单步大增量 IK 会卡死**：一步解"2 cm 位移 + 20° 偏航"时阻尼最小二乘容易落进局部极小，
   机械臂原地不动。改成一步内 3 次小增量插值 + 逐段 IK（`env.motion_substeps`），
   与上一个项目的笛卡尔插值执行一致。
4. **奖励设计缺陷**：撞桌惩罚在抓取位误触发（成功轨迹回报被压到 -40）；`success_bonus` 最初
   漏加进 reward；`hold_bonus > 0` 会让策略赖在抓取位不走（退化成 0 成功，默认已设 0）。

## 训练记录（按时间顺序）

| 阶段 | 设置 | 结果 |
| --- | --- | --- |
| 纯 PPO v1 | 4 万步，无归一化，std≈1 | 0/10，末端距目标 183 mm（几乎没动） |
| 纯 PPO v2 | 6 万步，修奖励 bug | 0/10，155 mm |
| 纯 PPO v3 | 10 万步，+VecNormalize，std≈0.37 | 0/20，34.9 mm，训练期 2.2% 成功 |
| 环境修复后 | 修 home 偏航/可达性/子步 IK | 脚本基线 3/12 → **12/12** |
| BC | 60 集示教，夹爪通道改二分类损失 | **20/20**，抬升 26.4 mm |
| BC + PPO | 5k/20k/25k 步 | 0/20，退化 |

## 下一步

- PPO 端到端：把 episode 预算和探索放到 GPU 机器上跑 50 万步以上，并给"闭合后保持"加势函数奖励；
- 微调时用 KL 约束（`target_kl` + 小 lr）或 DAgger 方式混合示教数据，避免策略漂离示教行为；
- 把几何检测换成 GraspNet 的倾斜抓取，检验策略在非顶抓位姿上的泛化；
- 域随机化（摩擦/质量/相机噪声）后再谈 sim-to-real。

## 已知限制

- **PPO 端到端还没学会完整动作**（40k 步只学到接近）；能用的是 BC 策略，它从脚本示教学来，
  属于模仿学习而非纯 RL —— 完整动作已跑通，但"PPO 自主探索学会抓取"尚未达成；
- BC 之后继续用 PPO 微调会退化（0/20）：优势估计噪声把策略推离示教行为，需要 KL 约束或 DAgger；
- 本机无 NVIDIA GPU，训练与推理都在 CPU 上，吞吐约 100 步/秒（每步含 3 次 IK 插值）；
- 目标位姿来自几何检测（顶抓），未接入 GraspNet 的倾斜抓取；
- 训练时用物体真值中心裁剪点云代替 VLM + SAM 分割，接真实感知时会有分割误差；
- 物体随机化范围收敛为位置 ±8 mm、偏航 ±20°：再大时腕关节到限位、抓取位姿不可达；
- 未做域随机化（摩擦、质量、相机噪声），sim-to-real 未验证；只做抓取 + 抬升，没有放置流程。
