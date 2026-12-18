<h1 align="center">RoboDive v2</h1>

<p align="center">
  <strong>Full-Duplex Streaming Embodied Harness Built Cleanly on Apache-2.0 HexaShell</strong>
</p>

<p align="center">
  English · <a href="README_zh.md">简体中文</a> · <a href="README_HEXASHELL.md">Upstream HexaShell README</a>
</p>

---

## Overview

**RoboDive v2** is a full-duplex streaming embodied control harness built as a clean, non-invasive layer (`robodive_v2/`) on top of [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) (Apache-2.0). Upstream `hexashell/`, `xpolicylab/`, `LICENSE`, and `NOTICE` are kept strictly unmodified.

Standard turn-based robot coding agents suffer from a stop-and-wait loop: the robot freezes while waiting for a full VLM/LLM response, executes an entire code cell open-loop without reacting to mid-motion object disturbances or slip, and spends uniform high reasoning budget even on clean, routine turns. **RoboDive v2** replaces this stop-and-wait loop with a three-tier streaming architecture:

- **System 2 — Full-Duplex Streaming Planner & Adaptive Effort Router (`robodive_v2/duplex/`)**
  - **Streaming AST Early Dispatch (`stream_ast.py`, `streaming_gateway.py`, `responses_gateway.py`)**: Parses incoming Python statements incrementally during LLM token streaming and dispatches safe, reversible motion primitives before full generation finishes, while deferring irreversible releases until stream completion and argument validation.
  - **Adaptive Reasoning Effort with Sticky Anomaly Lock (`effort_router.py`)**: Uses lightweight reasoning effort on clean, well-localized routine turns and immediately locks back to full baseline reasoning effort (`LOCKED_BASE`) for the remainder of the episode upon the first runtime error, obstacle block, target drift, slip, empty grasp, or verification escalation.
  - **Zero-Wait Real-Time Safety Boundary (`safety_boundary.py`, `stuck_detector.py`, `double_buffer.py`)**: Enforces capture-time observation bindings, fresh-observation open locks, and deadline guards so stale commands never execute after a disturbance.

- **System 1 — Continuous Online Visual Monitoring (`robodive_v2/sys1/`, `robodive_v2/perception/`)**
  - **Pure-RGB Motion & Frame Validity Monitoring (`motion_monitor.py`, `frame_tracker.py`, `sam3_tracker_sidecar.py`, `checkpoint_tracker.py`)**: Monitors frame validity, scene motion, and optional SAM3 tracking checkpoints using pure RGB observations (`use_depth=False`).
  - **Active Perception & Geometry Guard (`active_look.py`, `geometry_t3j.py`, `thing_cache.py`)**: Preserves pure-RGB multi-view triangulation while avoiding redundant view sweeps when target and destination are already localized.

- **System 0 — Reactive Physical Control & Bimanual Coordination (`robodive_v2/sys0/`)**
  - **Preemptive Mid-Motion Execution (`live_driver.py`, `preempt.py`, `compliant_contact.py`)**: Executes live joint-step motion with midpoint health checks, in-dispatch contact micro-stall abort, and independent per-arm slip / grasp-width tracking.
  - **Bimanual Staggered Coordination (`dual_arm_queue.py`, `hexashell_bridge.py`)**: Coordinates dual-arm manipulation without falling back to blind sequential execution after partial legs.

---

## Evaluation Settings

All headline results use **strict paired same-window evaluation** comparing RoboDive v2 directly against the unmodified synchronous `HexaShell` baseline under identical tasks, seeds, simulator instances, model endpoint (`gpt-6.2-astra` via OpenAI Responses API), pure-RGB cameras (`use_depth=False`), and official step limits. Latency is reported transparently as **end-to-end wall-clock completion time** (including all cloud waiting, rendering, perception, and physics execution).

| Benchmark | Simulator & Embodiment | Official Split / Scope | Sync Baseline Effort | Primary Metrics |
|---|---|---|---|---|
| **LIBERO-Pro 2.0** | MuJoCo, single-arm Franka Panda (front + wrist RGB, no depth) | **339 episodes** across 8 tasks (8 Base + 172 Static + 159 Dynamic; 330 runnable + 9 symmetric upstream simulator errors retained in the 339 denominator) | `high` (100% turns) | Official SR (95% Bootstrap & Newcombe-Wilson CI), Dynamic SR, end-to-end wall clock (`P50 / Mean / P90`), turns |
| **LIBERO-Pro 2.0 Real-Time Stress** | MuJoCo with unified **20 Hz `hold_still` real-time clock** (`stress_max_steps=4000`) | **32 episodes** (paired same-window) | `high` (100% turns) | SR under live world ticking during cloud waits, end-to-end wall clock, 20 Hz tick fidelity |
| **RoboDojo** | Isaac Sim, dual-arm ARX X5 (head + dual-wrist RGB, no depth, agent-track rules, no skills) | **170 episodes** (34 tasks × 5 layouts, seed 0, layouts 10–14) | `xhigh` (100% turns) | Official SR (95% CI), end-to-end wall clock (`P50 / Mean / P90`), turns |

---

## Verified Benchmark Results

### 1. LIBERO-Pro 2.0 — Official Full 339-Episode Paired Pareto Frontier

| Variant | Official SR (339 eps) | Runnable SR (330 eps) | Static (172) / Dynamic (159) | Success Wall Clock `P50 / Mean / P90` | Common-Success Speedup | All-Valid Speedup | Avg Turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sync `HexaShell` (`100% high`, Round 7 paired) | 270/339 (79.65%) | 270/330 (81.82%) | 83.14% / 74.84% | 45.07s / 52.60s / 85.62s | 1.00× | 1.00× | 7.10 |
| **Best Balanced (`main`, `16fe4f2`, Sticky Lock)** | **271/339 (79.94%)** (+0.29pp, 95% CI `[-2.95, +3.54]pp`) | **271/330 (82.12%)** | **84.30% (+1.16pp)** / 74.84% (`goal_t3 9/42 vs 4/42`) | **34.08s / 44.91s / 81.71s** (**1.32× / 1.17× / 1.05×**) | **1.18×** (`[1.11×, 1.26×]`) | **1.21×** (`P50 1.25×, P90 1.27×`) | **5.28** (**-25.6%**) |
| Highest SR (`100% high` same-effort, Round 4) | **276/339 (81.42%)** (+0.88pp, 95% CI `[-2.06, +3.83]pp`) | **276/330 (83.64%)** | **+1.74pp** / -0.63pp | **1.28× / 1.11×** | **1.13×** | — | **-17.4%** |
| Fastest Speed (Relaxed Adaptive, Round 5) | 268/339 (79.06%) (-3.24pp vs 279/339) | 268/330 (81.21%) | — | **1.39× / 1.38× / 1.38×** | **1.35×** (`[1.26×, 1.44×]`) | **1.31×** | **-29.7%** |
| Tiered-Short Adaptive (Round 8) | 263/339 (77.58%) (-3.24pp vs 274/339) | 263/330 (79.70%) | -4.65pp / -1.26pp | **1.39× / 1.28× / 1.18×** | **1.26×** (`[1.20×, 1.31×]`) | **1.24×** (`P90 1.31×`) | **-28.4%** |

- **20 Hz Real-Time Clock Stress Test (`32×2` paired, `main` `16fe4f2`)**:
  - **SR**: **31/32 (96.88%)** vs sync **29/32 (90.62%)** (**+6.25pp, 2W/0L**, zero losses).
  - **End-to-End Wall Clock (All 32)**: **1.14×** Mean / **1.20×** P90, turns `-20.9%`, with `96.1%–96.9%` wall-expected 20 Hz tick fidelity (`0` errors).
- **Pure-Architecture Control (No Prompt Edits, `128×2` paired)**:
  - **SR**: **112/128 (87.50%)** vs sync **104/128 (81.25%)** (**+6.25pp, `p = 0.0386`**); **Dynamic 53/64 vs 48/64 (+7.81pp, 5W/0L, both 95% CIs strictly > 0)**.
- **Key Ablation Findings**:
  - *Same-effort control (`100% high`, 64×2)*: disabling adaptive routing drops speedup to `1.09×` with no SR gain.
  - *Holding-phase effort ablation (`n=96` paired)*: dropping `holding` turns to `low` degrades SR by `-12.50pp` (`Static -25.00pp`); `holding` turns must remain at `high`.
  - *3-seed crossover tracker ablation (`192×2` paired)*: disabling the heavy SAM3 checkpoint tracker while retaining 0-VRAM `FrameValidityGate + PureRGBMotionMonitor` achieved **161/192 (83.85%)** vs **151/192 (78.65%)** (`Dynamic +8.33pp, p = 0.0386`) and lower latency.

### 2. RoboDojo — Official 170-Episode Paired Evaluation

- **34-Task Fast Screen (`34×2` paired, completed)**:
  - **Adaptive**: **30/34 (88.24%)** vs sync **28/34 (82.35%)** (**+5.88pp**), Success Wall **1.19×** Mean (Common **P50 1.49× / Mean 1.24×**), turns `-38.4%`.
  - **Fixed `xhigh`**: **29/34 (85.29%)** vs **28/34 (82.35%)** (**+2.94pp**), turns `-11.5%`.
- **Official Full `170×2` Paired Evaluation (`169/170` paired completed, `0` policy errors; 1 layout `fill_egg_holder_s0_l11` symmetrically absent on both sides)**:
  - **Paired SR (`n=169`)**: **146/169 (86.39%)** vs sync **145/169 (85.80%)** (**+0.59pp, 15W/14L**, Bootstrap 95% CI **`[-5.92, +7.10]pp`**, passes both point-estimate `≥ -1.0pp` and 95% CI lower-bound `≥ -6.0pp` gates).
  - **Conservative 170-Episode Official Denominator**: **146/170 (85.88%)** vs **145/170 (85.29%)** (**+0.59pp**).
  - **End-to-End Full Wall Clock (`P50 / Mean / P90`)**:
    - All Successes (`145 vs 146`): `286.2s / 307.2s / 502.4s → 230.0s / 266.6s / 484.4s` (**P50 1.24× / Mean 1.15× / P90 1.04×**), turns `18.38 → 12.59` (**-31.5%**).
    - Common Successes (`n=131`): `255.1s / 297.6s / 500.7s → 198.4s / 254.0s / 471.5s` (**P50 1.29× / Mean 1.17× / P90 1.06×**), turns `17.96 → 11.93` (**-33.6%**).
- A pre-audited Phase-2 bimanual speedup branch (`adaptive_med_w12` + stricter `robot.both()` parallelization) is archived on branch `feat/robodojo-phase2-ready`.

---

## Repository Structure

```text
.
├── robodive_v2/                  # RoboDive v2 implementation (zero edits to upstream)
│   ├── integrated.py             # Unified System-0/1/2 runtime integration
│   ├── duplex/                   # Streaming gateway, AST dispatch, effort router, safety boundary
│   ├── sys0/                     # Live joint driver, preemption, compliant contact, dual-arm queue
│   ├── sys1/                     # SAM3 tracking sidecar, checkpoint tracker, motion monitor
│   ├── perception/               # Pure-RGB geometry guard, active look, thing cache
│   └── eval/                     # Paired benchmark adapters & 20 Hz real-time stress server
├── tests/                        # Unit & replay test suite (116+ RoboDive v2 tests)
├── hexashell/                    # Unmodified upstream HexaShell (Apache-2.0)
├── xpolicylab/                   # Unmodified upstream policy evaluation harness
├── LICENSE                       # Apache License 2.0
└── NOTICE                        # Upstream attribution
```

---

## Quick Start

### 1. Run Unit & Replay Tests

```bash
python3 -m pytest -q tests/test_robodive_v2*.py robodive_v2/
```

### 2. Start the Optional SAM3 Visual Tracking Sidecar

```bash
python3 -m robodive_v2.sys1.sam3_tracker_sidecar --host 127.0.0.1 --port 8100
```

### 3. Run Paired Evaluation

See `robodive_v2/eval/xpl_policy.py` and `robodive_v2/eval/liberopro2_stress_server.py` for CLI flags supporting both synchronous baseline (`--mode sync_baseline`) and RoboDive v2 streaming (`--mode robodive_v2 --adaptive-effort adaptive_fast`), as well as 20 Hz real-time clock stress testing.

For upstream environment installation (MuJoCo / LIBERO-Pro 2.0 / Isaac Sim / RoboDojo), refer to [README_HEXASHELL.md](README_HEXASHELL.md).

---

## License & Attribution

- Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
- Built cleanly on top of upstream [HexaFuture/HexaShell](https://github.com/HexaFuture/HexaShell) without modifying upstream `hexashell/` or `xpolicylab/` source files.
