# myCobot 280 M5 强化学习抓取、放置与叠放（MuJoCo）

在 MuJoCo 里重建 myCobot 280 M5 + 自适应两指夹爪 + RGB-D 相机。先用空载示教学会
"把手移到任意位姿、把夹爪放到任意开度"，再用 PPO 在随机场景里学会完整回合：
**抓取 → 抬升 → 持物回位 → 放到蓝区或叠到方块顶面 → 空爪回位**。
一句中文指令（如"夹取绿色方块到蓝色方块上"）即可驱动训练好的权重在仿真里执行。

![初始场景](src/mycobot_rl_grasp/images/01_scene.png)

## 流程

```
MuJoCo 场景（桌面 + 红/绿/蓝方块 + 苹果 + 蓝色放置区 + 视角相机）
   │ 中文指令
   ▼
离线文字解析（或 --vlm 在线识别）→ 抓取物 + 落点（蓝区 / 某方块顶面）
   ▼
课程环境：56 维观测（位姿误差、物体相对位姿、支撑间隙与余量、阶段位），7 维连续动作
   │
   ├── BC         空载六轴位置/姿态 + 夹爪开度（七维动作），Smooth L1 拟合
   ├── Critic     冻结 BC 与探索方差，用随机抓取回合的折扣回报拟合价值
   ├── 抓取 PPO   抓取、抬升、持物回位
   └── 放置 PPO   蓝区放置、方块叠放、松爪、空爪回位
   ▼
底层控制   原 PD、PD 加重力补偿或五次平滑参考加六轴力矩 PPO
   ▼
MuJoCo 窗口播放 / 过程图落盘
```

上层抓放训练逐级继承权重，网络结构为 `56 → 256 → 256` 的两条残差分支（Actor / Critic），
每个训练脚本顶部都有可直接修改的参数。奖励、终止条件与课程边界的细节见
[训练流程、奖励和终止条件](docs/training_curriculum.md)。

## 完整抓放与底层力矩控制

### 图 11 · 持物到位后的末端位置误差

在 MuJoCo 中，三种控制器从相同的夹持状态出发，沿同一条轨迹搬运苹果或方块。
在三组都完成搬运的 85 个配对样本中，力矩 PPO 在到位后最后 0.5 秒的平均末端误差为 **0.00481 mm**，PD 加重力补偿为 **0.03594 mm**。图中纵轴采用对数刻度。

![图 11　原 PD、PD 加重力补偿和力矩 PPO 夹持苹果及红、绿、蓝方块时的 TCP 位置误差](src/mycobot_rl_grasp/images/11_motion_tcp_error.png)

### 图 12 · 从空爪出发到回位的完整任务成功率

最终双层 PPO 在五类任务中共完成 **102/120 次（85.0%）**。每类任务从初始位空爪出发 24 次，接近或夹取失败也计入分母。抓取任务要求持物回位，蓝区放置和叠放还需放稳物体、松爪、撤离并空爪回位。

![图 12　最终双层 PPO 抓取苹果和方块并持物回位、放置到蓝区及叠放方块的完整任务成功率](src/mycobot_rl_grasp/images/12_grasp_task_success.png)

### 运行与复现

在工作空间根目录执行 `./grasp_torque.sh demo` 运行双层 PPO。`./evaluate_tasks.sh` 复测持物运动和五类完整任务，`./evaluate_tasks.sh --stage plot` 从已有数据重绘图 11 和图 12。详见[样本与判定规则](docs/loaded_tasks.md)。

`./grasp_torque.sh` 保留原四组对照，结果单独写入实验目录。详见[训练、状态与评测细节](docs/grasp_torque.md)。

持物精度训练用 `./evaluate_tasks.sh --stage hold`。运行时自动读取 `hold_ppo.npy`，缺少该权重时只运行原六轴力矩策略。实验代码统一放在 [experiments](src/mycobot_rl_grasp/experiments/)，早期 PPO 加 PD 的对照位于 `experiments/legacy/`。

主程序在有抓放微调权重时默认使用六轴力矩 PPO，缺少该权重时沿用原 PD。运行日志会显示实际选项。可在主程序中用 `--servo pd`、`--servo pd_g` 或 `--servo torque` 指定。原来的抓取和放置训练脚本仍用原位置伺服，底层力矩微调单独执行。

## 空载运动控制对照

在本工作空间根目录运行 `./torque_motion.sh --stage test`，用独立训练的六轴力矩策略复测原 PD、PD 加重力补偿与 PPO。
[训练和评测说明](docs/torque_motion.md) · [空载末端误差](artifacts/experiments/torque_motion/11_motion_tcp_error.png)

早期实验 `./compare_motion.sh` 使用已有抓取权重，比较原 PD、PD 加重力补偿和 PPO 加原 PD。
[实验说明与数据解读](docs/motion_control.md)包含第二关节 30° 定角实验、预抓取到位实验及速度上限对照。

## 快速开始

仓库包含源码、仿真资产、主训练曲线和演示图。权重、轨迹、逐回合记录和历史实验目录保留在本地。首次克隆后请先按下面的顺序训练上层策略，或将已有权重和配套配置恢复到 `artifacts/`。要复现力矩控制结果，在上层训练完成后从工作空间根目录依次运行 `./torque_motion.sh --stage all`、`./grasp_torque.sh --stage all`、`./evaluate_tasks.sh --stage hold` 和 `./evaluate_tasks.sh`。

```bash
conda create -n vlm_grasp python=3.10 -y
conda activate vlm_grasp
pip install -r requirements.txt

# 无图形环境下用离屏渲染，训练和播放都需要
export MUJOCO_GL=egl
```

四个训练入口按顺序运行（在 `rl_grasp_ws/src/mycobot_rl_grasp` 下）：

| 文件 | 训练内容 | 默认输入 |
| --- | --- | --- |
| [train_bc.py](src/mycobot_rl_grasp/train_bc.py) | 空载六轴移动和姿态调整 | `artifacts/bc/demonstrations`，默认从头训练 |
| [train_critic.py](src/mycobot_rl_grasp/train_critic.py) | 冻结 BC，拟合随机抓取回合的价值 | `artifacts/bc/checkpoint.zip` |
| [train_ppo_grasp.py](src/mycobot_rl_grasp/train_ppo_grasp.py) | 抓取、抬升、持物回位 | `artifacts/critic/checkpoint.zip` |
| [train_ppo_place.py](src/mycobot_rl_grasp/train_ppo_place.py) | 蓝区放置与方块叠放 | `artifacts/ppo_grasp/checkpoint.zip` |

```bash
python train_bc.py
python train_critic.py
python train_ppo_grasp.py
python train_ppo_place.py --dry-run    # 只核对路径与预算
```

也可在 IDE 中打开对应的 `train_*.py`，改完文件顶部参数直接点运行。默认写入
`artifacts/bc`、`artifacts/critic`、`artifacts/ppo_grasp`、`artifacts/ppo_place`，覆盖同阶段的
同名训练文件；`--out`、`--init` 可改到实验目录。BC 和 Critic 修改 `MAX_EPOCHS`、
`EARLY_STOP_PATIENCE`；PPO 在 `SETTINGS` 中修改 `episodes`、`eval_every`、`plateau_tolerance`，
`fixed_budget=True` 表示跑满轮数。同阶段续训把 `init` 指向该阶段的 `checkpoint.zip`（验证最佳）
或 `last_checkpoint.zip`（最近验证点），加载权重后重新开始训练记录。

重新采集示教用 `python -m mycobot_rl_grasp.collect_demonstrations --help`；
`tools/` 用于构建仿真资产和检查环境。

## 怎么用

```bash
cd src/mycobot_rl_grasp

# 默认加载统一放置权重，执行入口文件里的默认指令（绿方块叠到蓝方块上）
python -m mycobot_rl_grasp.main
python -m mycobot_rl_grasp.main --command "把红色方块放到蓝色区域" --seed 47 --speed 0.5

# 控制开关
python -m mycobot_rl_grasp.main --no-viewer --command "夹取绿色方块到蓝色方块上"
python -m mycobot_rl_grasp.main --model ../../artifacts/ppo_grasp/checkpoint.zip
python -m mycobot_rl_grasp.main --rgbd-support --command "夹取绿色方块到蓝方块上"   # 深度估计支撑顶面
python -m mycobot_rl_grasp.main --vlm --command "把苹果夹取到蓝色区域内"           # 在线 VLM 定位

# 保存每个阶段的过程图
python -m mycobot_rl_grasp.main --images --images-dir images/zone
```

终端打印阶段、累计奖励和回合结果（含 `success`、`failure`、`placed`、`final_home`）。
窗口默认保留在回合结束时的画面，可用鼠标调整视角；无图形环境用 `--no-viewer`。

## 过程图

`--images` 在每个阶段结束时从 `overview_cam` 截一帧，命名与阶段一一对应，落在
`images/` 或 `--images-dir` 指定的目录：

| 序号 | 文件 | 阶段结束时的画面 |
| --- | --- | --- |
| 01 | `01_scene.png` | 复位后的初始场景（含全部物体与蓝区） |
| 02 | `02_above_target.png` | 预抓取位姿对齐 |
| 03 | `03_grasped.png` | 夹爪闭合、双侧接触 |
| 04 | `04_lifted.png` | 抬起到设定高度 |
| 05 | `05_carry_home.png` | 持物回到待机位 |
| 06 | `06_above_support.png` | 移到支撑面上方（蓝区或支撑方块） |
| 07 | `07_released.png` | 松爪、物块落到支撑面 |
| 08 | `08_retreated.png` | 夹爪撤离 |
| 09 | `09_finished.png` | 空爪回位、回合结束 |

叠放（`夹取绿色方块到蓝色方块上`）：

| 预抓取 | 夹持抬升 | 持物回位 |
| --- | --- | --- |
| ![预抓取](src/mycobot_rl_grasp/images/02_above_target.png) | ![抬升](src/mycobot_rl_grasp/images/04_lifted.png) | ![回位](src/mycobot_rl_grasp/images/05_carry_home.png) |

| 支撑面上方 | 松爪放置 | 完成回位 |
| --- | --- | --- |
| ![支撑面上方](src/mycobot_rl_grasp/images/06_above_support.png) | ![松爪](src/mycobot_rl_grasp/images/07_released.png) | ![完成](src/mycobot_rl_grasp/images/09_finished.png) |

蓝区放置（`把红色方块放到蓝色区域`）：

| 持物回位 | 蓝区上方 | 松爪入区 | 完成回位 |
| --- | --- | --- | --- |
| ![回位](src/mycobot_rl_grasp/images/zone/05_carry_home.png) | ![蓝区上方](src/mycobot_rl_grasp/images/zone/06_above_support.png) | ![松爪](src/mycobot_rl_grasp/images/zone/07_released.png) | ![完成](src/mycobot_rl_grasp/images/zone/09_finished.png) |

## 关键实现

- **动作与观测**：动作是六轴关节增量加夹爪开度增量（7 维）。观测 56 维，含关节位置/速度/
  指令与误差、TCP 位置与姿态误差、TCP 线速度/角速度、夹爪位置与目标开度、抓取/放置模式位、
  物体相对落点、物体速度、支撑间隙与边界余量。观测里的夹爪目标开度按阶段给出：TCP 距抓取位姿
  2 cm 内及搬运阶段闭合，放置阶段张开。
- **课程环境**：一个回合按 接近 → 抓取 → 抬升 → 持物回位 → 支撑面上方 → 放置 → 撤离 →
  空爪回位 推进，每个阶段有独立时限（90/105/60/100 步），整回合上限 420 步。策略只选择动作，
  阶段参考位姿由 IK 给出；蓝区与方块顶面共用同一套放置动作分支。
- **放置判定**：松爪后手指仍贴着物块不算失去支撑；方块落到支撑面、投影余量在容差内、
  速度足够小并稳定 12 步才记为放置成功。叠放收尾允许手指擦过支撑方块。
- **抓取判定**：双侧夹持稳定 2 步进入抬升，抬升到 25 mm 并保持 6 步记抬升成功；
  碰撞、夹错物体、搬运脱手、支撑块被推倒都会立即结束回合。
- **PPO**：每次优化只用一个新随机场景的完整回合（on-policy、单回合缓冲）。抓取和放置的
  网络宽度固定 256 + 残差，探索标准差为机械臂 0.03/夹爪 0.10；加载权重后重新设置，
  保证同一 `--seed` 可复现。

## 结果

| 项目 | 结果 |
| --- | --- |
| BC（七维动作） | 验证 Smooth L1 0.000515，测试 0.000395；另抽 24 个空载目标闭环通过 20 个 |
| Critic | 验证 MSE 7.046，测试 2.748 |
| 抓取 PPO | 300 轮，独立 20 个新场景 11 次成功（6 次为夹取阶段碰撞） |
| 放置 PPO | 300 轮，最佳第 260 轮，独立 20 个新场景 85%（叠放 11/12、蓝区 6/8），验证峰值 100% |
| 语言执行 | 叠放与蓝区指令各跑通一次完整回合（`success`、`placed`、`final_home` 均为真） |

放置课程的训练奖励与验证曲线（蓝线=每回合实际回报，橙线=最近 5 回合滑动均值；
验证图另画蓝区与叠放两类任务的成功率）：

| 训练奖励 | 独立验证 |
| --- | --- |
| ![训练奖励](artifacts/ppo_place/training_rewards.png) | ![验证](artifacts/ppo_place/validation.png) |

BC 与 Critic 的损失曲线见 [BC 损失](artifacts/bc/loss.png)、[Critic 损失](artifacts/critic/loss.png)，
抓取 PPO 的曲线见 [训练奖励](artifacts/ppo_grasp/training_rewards.png)、
[验证](artifacts/ppo_grasp/validation.png)。权重与逐回合 CSV 不入库，运行训练脚本后写入 `artifacts/`。

## 目录结构

```
rl_grasp_ws/
├── requirements.txt
├── docs/                            # 训练、力矩控制和评测说明
├── artifacts/                       # 只提交主训练曲线和文档引用的实验图
└── src/
    ├── mycobot_rl_grasp/            # 本项目主体
    │   ├── mycobot_rl_grasp/        # 环境 / 策略 / 训练循环 / 语言执行入口
    │   ├── configs/rl.yaml          # 场景、奖励、时限等全部参数
    │   ├── assets/                  # 生成的 MJCF 与 STL
    │   ├── experiments/             # 力矩训练、评测与绘图
    │   ├── images/                  # 抓放过程图、持物误差和任务成功率
    │   ├── tests/                   # 回归测试
    │   └── tools/                   # build_mjcf / convert_meshes / smoke_test
    └── robot_arm/                   # 模型来源：URDF/xacro、网格、相机参数
```

本链路不依赖 ROS 2 / MoveIt / Gazebo；`robot_arm` 只提供运动学与网格，MJCF 由
`tools/build_mjcf.py` 生成。回归测试位于 [tests](src/mycobot_rl_grasp/tests)，可用
`python -m unittest discover -s tests` 运行。

## 已知限制

- 策略只在 MuJoCo 里训练，真机需要重新标定相机、接触刚度和夹持力；
- 夹取阶段的碰撞会直接结束回合，独立测试里多数失败来自这里，不是放置逻辑；
- 叠放要求支撑方块顶面可达且未被遮挡，回合内不做避障重规划；
- 判定只看几何与速度，未接入力/触觉反馈；放置容差为约 7 mm 的边沿余量；
- 回合与各阶段都有固定时限，超时按失败处理。
