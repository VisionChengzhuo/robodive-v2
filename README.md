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

- **System 1 — Continuous Online Visual Tracking (`robodive_v2/sys1/`, `robodive_v2/perception/`)**
  - **SAM3 Checkpoint Tracker Sidecar (`sam3_tracker_sidecar.py`, `checkpoint_tracker.py`)**: Runs a dedicated GPU tracking sidecar to monitor target object drift and carried-object presence across motion checkpoints using pure RGB observations (`use_depth=False`).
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
| **RoboDojo** | Isaac Sim, dual-arm ARX X5 (head + dual-wrist RGB, no depth, agent-track rules, no skills) | **170 episodes** (17 tasks × 10 official episodes) | `xhigh` (100% turns) | Official SR (95% CI), end-to-end wall clock (`P50 / Mean / P90`), turns |

---

## Verified Benchmark Results

### 1. LIBERO-Pro 2.0 — Official Full 339-Episode Paired Evaluation

| Configuration | Official SR (339 eps) | Runnable SR (330 eps) | Static SR (172) | Dynamic SR (159) | Success Wall Clock `P50 / Mean / P90` | Common-Success Speedup | All-Valid Speedup | Avg Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sync `HexaShell` (`100% high`, Round 7 paired) | 270/339 (79.65%) | 270/330 (81.82%) | 143/172 (83.14%) | 119/159 (74.84%) | 45.07s / 52.60s / 85.62s | 1.00× | 1.00× | 7.10 |
| **RoboDive v2 (`16fe4f2`, Sticky Lock Adaptive)** | **271/339 (79.94%)** (+0.29pp, 95% CI `[-2.95, +3.54]pp`) | **271/330 (82.12%)** | **145/172 (84.30%)** (+1.16pp) | **119/159 (74.84%)** (0.00pp, `D13–D16 +3.12pp`) | **34.08s / 44.91s / 81.71s** (**1.32× / 1.17× / 1.05×**) | **1.18×** (`[1.11×, 1.26×]`) | **1.21×** (`P50 1.25×, P90 1.27×`) | **5.28** (**-25.6%**) |

- On the hardest dynamic perturbation task `goal_t3`, RoboDive v2 achieves **9/42** vs sync baseline **4/42** (**+5 episodes**, 9W/4L).
- **20 Hz Real-Time Clock Stress Test (`32×2` paired, `16fe4f2`)**:
  - **SR**: **31/32 (96.88%)** vs sync **29/32 (90.62%)** (**+6.25pp, 2W/0L**, zero losses).
  - **End-to-End Wall Clock (All 32)**: **1.14×** Mean / **1.20×** P90, turns `-20.9%`, with `96.1%–96.9%` wall-expected 20 Hz tick fidelity (`0` errors).
- **Earlier Full 339-Episode Tradeoff Reference Points** (all zero-drift paired):
  - *Full-`high` baseline-matched variant*: **276/339 (81.42%)** vs **273/339 (80.53%)** (**+0.88pp**, 95% CI `[-2.06, +3.83]pp`), Success Wall `P50 1.28× / Mean 1.11×`.
  - *Aggressive stateless adaptive variant*: Success Wall **`P50 1.39× / Mean 1.38× / P90 1.38×`** (Common `1.35×`, turns `-29.7%`), SR `268/339 (79.06%)` vs `279/339 (82.30%)` (which motivated the sticky anomaly lock in `16fe4f2`).

### 2. RoboDojo — Official 170-Episode Paired Evaluation (In Progress)

- **Latest Paired Snapshot (`n=92` paired episodes completed on identical window)**:
  - **SR**: **76/92 (82.61%)** vs sync **74/92 (80.43%)** (**+2.17pp, 13W/11L**).
  - **Common-Success End-to-End Wall Clock (`n=63`)**: `396.8s → 334.0s` (**1.19×** Mean, `P50 1.12×`, `P90 1.16×`), turns `20.41 → 14.14` (**-30.7%**).
- Full `170×2` final audited results will be updated here upon completion.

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

### 2. Start the SAM3 Visual Tracking Sidecar (Optional / Recommended for Dynamic Tasks)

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
