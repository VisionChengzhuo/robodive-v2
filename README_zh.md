<h1 align="center">RoboDive v2</h1>

<p align="center">
  <strong>基于 Apache-2.0 HexaShell 无侵入重建的全双工流式具身控制框架</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文 · <a href="README_HEXASHELL_zh.md">上游 HexaShell 中文文档</a>
</p>

---

## 项目简介

**RoboDive v2** 是基于 [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell)（Apache-2.0）构建的全双工流式具身控制框架。所有新增实现均隔离在 `robodive_v2/` 与对应测试中，**未修改上游 `hexashell/`、`xpolicylab/`、`LICENSE` 与 `NOTICE`**。

传统回合制具身代码智能体采用“停下来等模型想完 → 开环跑完一整段代码 → 再拍照提问”的同步循环，不仅在等待云端推理时机械臂全程空等，也无法在运动中途响应物体移动、碰撞阻挡或滑脱。**RoboDive v2** 通过三层全双工架构打破这一瓶颈：

- **System 2 — 全双工流式规划与自适应推理路由（`robodive_v2/duplex/`）**
  - **流式 AST 提前派发（`stream_ast.py`, `streaming_gateway.py`, `responses_gateway.py`）**：在模型流式吐出代码期间增量解析语法树，安全可逆的移动指令提前下发，不可逆释放动作严格延迟至流结束且参数校验通过后执行。
  - **带异常粘性锁的自适应推理深度（`effort_router.py`）**：在场景干净、目标定位清晰且无异常的常规回合自动切换轻档推理提速；一旦首次出现运行错误、碰撞阻挡、目标漂移、滑脱、空抓或终局核验升级，立即永久锁回基线满档推理（`LOCKED_BASE`），避免动态难局掉分。
  - **实时安全边界（`safety_boundary.py`, `stuck_detector.py`, `double_buffer.py`）**：绑定观测采样时刻与新鲜观测放开锁，防止扰动后执行过期指令。

- **System 1 — 连续在线视觉监测（`robodive_v2/sys1/`, `robodive_v2/perception/`）**
  - **纯 RGB 运动与帧有效性监测（`motion_monitor.py`, `frame_tracker.py`, `sam3_tracker_sidecar.py`, `checkpoint_tracker.py`）**：基于纯 RGB 图像（`use_depth=False`）实时监测画面异常、场景变化以及可选的 SAM3 检查点追踪。
  - **纯 RGB 多视角几何与主动观察（`active_look.py`, `geometry_t3j.py`, `thing_cache.py`）**：保留纯 RGB 三角测量定位能力，并在目标与目的地均已定位时省去冗余巡视。

- **System 0 — 实时反应式物理控制与双臂协同（`robodive_v2/sys0/`）**
  - **运动中可抢占控制（`live_driver.py`, `preempt.py`, `compliant_contact.py`）**：执行关节级实时步进控制，支持中点健康检查、接触微停滞即时中止与双臂独立滑脱/抓宽追踪。
  - **双臂错峰协同（`dual_arm_queue.py`, `hexashell_bridge.py`）**：协调双臂并发与错峰避碰，避免半程执行后盲目回退串行。

---

## 评测设置（Evaluation Settings）

所有核心数据均采用**严格同窗双边配对评测**：RoboDive v2 与未改动同步基线 `HexaShell` 在完全相同的任务列表、随机种子、仿真器环境、纯 RGB 视角（`use_depth=False`）、模型接口（`gpt-6.2-astra`，OpenAI Responses API）和官方步数上限下并行对测。耗时口径统一采用**包含全部云端等待、感知、渲染与物理执行的端到端全墙钟完成时间**。

| 基准测试 | 仿真器与机器人形态 | 官方评测规模 | 同步基线推理档位 | 核心指标 |
|---|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo，Franka Panda 单臂（前视 + 腕部纯 RGB，无深度） | **339 局**（8 任务：Base 8 + Static 172 + Dynamic 159；含 330 局可跑与 9 局对称上游仿真器错误，均保留在 339 官方分母内） | 全程 `high` | 官方成功率及 95% 置信区间、Dynamic 成功率、端到端全墙钟耗时（`P50 / Mean / P90`）、交互轮次 |
| **LIBERO-Pro 2.0 实时时钟压测** | MuJoCo + 统一 **20 Hz `hold_still` 实时时钟**（`stress_max_steps=4000`） | **32 局**（同窗双边配对） | 全程 `high` | 云端等待期间物理世界实时推进下的成功率、端到端耗时、20 Hz 步进保真度 |
| **RoboDojo** | Isaac Sim，ARX X5 双臂（头部 + 双腕纯 RGB，无深度，Agent-track 规则，无 skills） | **170 局**（34 任务 × 5 布局，seed 0，layout 10–14） | 全程 `xhigh` | 官方成功率及 95% 置信区间、端到端全墙钟耗时（`P50 / Mean / P90`）、交互轮次 |

---

## 已验证评测结果

### 1. LIBERO-Pro 2.0 官方全量 339 局双边对测帕累托前沿

| 版本 | 官方成功率（339 局） | 可跑子集（330 局） | Static (172) / Dynamic (159) | 成功局端到端耗时 `P50 / Mean / P90` | 共同成功局提速 | 全量有效局提速 | 平均轮次 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 同步基线 `HexaShell`（全程 `high`，Round 7 配对） | 270/339 (79.65%) | 270/330 (81.82%) | 83.14% / 74.84% | 45.07s / 52.60s / 85.62s | 1.00× | 1.00× | 7.10 |
| **综合最佳版（`main`，`16fe4f2`，粘性锁自适应）** | **271/339 (79.94%)**（+0.29pp，95% CI `[-2.95, +3.54]pp`） | **271/330 (82.12%)** | **84.30% (+1.16pp)** / 74.84%（`goal_t3 9/42 vs 4/42`） | **34.08s / 44.91s / 81.71s**（**1.32× / 1.17× / 1.05×**） | **1.18×**（`[1.11×, 1.26×]`） | **1.21×**（`P50 1.25×, P90 1.27×`） | **5.28**（**-25.6%**） |
| 最高成功率版（全程 `high` 同档，Round 4） | **276/339 (81.42%)**（+0.88pp，95% CI `[-2.06, +3.83]pp`） | **276/330 (83.64%)** | **+1.74pp** / -0.63pp | **1.28× / 1.11×** | **1.13×** | — | **-17.4%** |
| 最高速度版（激进无锁降档，Round 5） | 268/339 (79.06%)（-3.24pp vs 279/339） | 268/330 (81.21%) | — | **1.39× / 1.38× / 1.38×** | **1.35×**（`[1.26×, 1.44×]`） | **1.31×** | **-29.7%** |
| 放宽短步冷却版（Round 8） | 263/339 (77.58%)（-3.24pp vs 274/339） | 263/330 (79.70%) | -4.65pp / -1.26pp | **1.39× / 1.28× / 1.18×** | **1.26×**（`[1.20×, 1.31×]`） | **1.24×**（`P90 1.31×`） | **-28.4%** |

- **20 Hz 实时时钟压测（32 局双边对测，`main` `16fe4f2`）**：
  - **成功率**：**31/32 (96.88%)** 对比同步基线 **29/32 (90.62%)**（**+6.25pp，2 胜 0 负**）。
  - **端到端耗时（全量 32 局）**：均值 **1.14×**、P90 **1.20×**，轮次 `-20.9%`，20 Hz 实时步进达成率 `96.1%–96.9%`（0 错误）。
- **纯架构对照（零提示词改动，128 局双边对测）**：
  - **成功率**：**112/128 (87.50%)** 对比同步基线 **104/128 (81.25%)**（**+6.25pp，`p = 0.0386`**）；**动态场景 53/64 vs 48/64（+7.81pp，5 胜 0 负，双口径 95% CI 严格 > 0）**。
- **关键消融发现**：
  - *同档关闭降档对照（全程 `high`，64 局）*：加速比降至 `1.09×` 且无成功率提升。
  - *持物阶段降档消融（`n=96` 配对）*：放开持物阶段降为 `low` 导致成功率下滑 `-12.50pp`（静态 `-25.00pp`），确认持物精细操作阶段必须保持 `high`。
  - *3 种子交叉追踪器消融（192 局配对）*：关闭重型 SAM3 检查点追踪、仅保留零显存 `FrameValidityGate + PureRGBMotionMonitor` 取得 **161/192 (83.85%)** vs **151/192 (78.65%)**（`Dynamic +8.33pp, p = 0.0386`）且延迟更低。

### 2. RoboDojo 官方 170 局双边对测（自然收官中）

- **34 任务全量快测（已完成）**：
  - **自适应档位**：**30/34 (88.24%)** vs 基线 **28/34 (82.35%)**（**+5.88pp**），成功局均值 **1.19×**（共同成功局 **P50 1.49× / Mean 1.24×**），轮次 `-38.4%`。
  - **固定 `xhigh`**：**29/34 (85.29%)** vs **28/34 (82.35%)**（**+2.94pp**），轮次 `-11.5%`。
- **官方全量 170 局双边对测（最新实时快照：`152/170 [89.4%]` vs `135/170 [79.4%]`，0 策略报错）**：
  - **已配对 135 局成功率**：**113/135 (83.70%)** vs 基线 **111/135 (82.22%)**（**+1.48pp，15 胜 13 负**）。
  - **端到端全墙钟耗时**：全部成功局 **P50 1.34× / Mean 1.22× / P90 1.11×**；共同成功局（98 局）`341.2s → 289.0s`（**P50 1.24× / Mean 1.18× / P90 1.13×**），轮次 `19.24 → 13.03`（**-32.3%**）。
- 已通过全量审计的 RoboDojo 第二阶段双臂提速分支（`adaptive_med_w12` + 强化 `robot.both()` 并行）同步备份在 `feat/robodojo-phase2-ready` 分支。

---

## 目录结构

```text
.
├── robodive_v2/                  # RoboDive v2 核心代码（零改动上游文件）
│   ├── integrated.py             # System-0/1/2 统一集成入口
│   ├── duplex/                   # 流式网关、AST 提前派发、自适应路由、安全边界
│   ├── sys0/                     # 实时关节驱动、抢占中止、柔顺接触、双臂队列
│   ├── sys1/                     # SAM3 在线追踪服务、检查点追踪、运动监测
│   ├── perception/               # 纯 RGB 几何保护、主动观察、物体缓存
│   └── eval/                     # 双边评测适配器与 20 Hz 实时时钟压测服务
├── tests/                        # 单元测试与回放测试套件（116+ 项 RoboDive v2 测试）
├── hexashell/                    # 未修改的上游 HexaShell（Apache-2.0）
├── xpolicylab/                   # 未修改的上游评测框架
├── LICENSE                       # Apache License 2.0
└── NOTICE                        # 上游版权声明
```

---

## 快速开始

### 1. 运行单元测试与回放测试

```bash
python3 -m pytest -q tests/test_robodive_v2*.py robodive_v2/
```

### 2. 启动可选的 SAM3 视觉追踪 Sidecar

```bash
python3 -m robodive_v2.sys1.sam3_tracker_sidecar --host 127.0.0.1 --port 8100
```

### 3. 运行双边评测

请参考 `robodive_v2/eval/xpl_policy.py` 与 `robodive_v2/eval/liberopro2_stress_server.py` 中的参数配置，支持同步基线（`--mode sync_baseline`）、RoboDive v2 流式模式（`--mode robodive_v2 --adaptive-effort adaptive_fast`）以及 20 Hz 实时时钟压测。

底层仿真器环境（MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo）安装方法请参考 [README_HEXASHELL_zh.md](README_HEXASHELL_zh.md)。

---

## 开源协议与致谢

- 本仓库遵循 **Apache License 2.0** 协议（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）。
- 在上游 [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) 之上无侵入构建，完整保留上游 `hexashell/` 与 `xpolicylab/` 源码与声明。
