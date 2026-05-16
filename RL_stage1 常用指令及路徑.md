# RL Stage 1 & Stage 2 — 常用指令及路徑

> MsPacman DQN（Stage 1）+ 聯邦多遊戲 RL（Stage 2）快速參考手冊
> 專案根目錄：`/home/yiliang/liang/AI_RL/`

---

## 目錄

**Stage 1 — MsPacman 單遊戲**
1. [環境設定](#1-環境設定)
2. [專案根目錄結構](#2-專案根目錄結構)
3. [程式碼架構 src/ai_rl/](#3-程式碼架構-srcai_rl)
4. [設定檔 configs/](#4-設定檔-configs)
5. [常用 make 指令](#5-常用-make-指令)
6. [訓練腳本 train_mspacman.py](#6-訓練腳本-train_mspacmanpy)
7. [評估腳本 eval_mspacman.py](#7-評估腳本-eval_mspacmanpy)
8. [錄製影片 record_gameplay.py](#8-錄製影片-record_gameplaypy)
9. [批量訓練 run_exp1_remaining.sh](#9-批量訓練-run_exp1_remainingsh)
10. [Checkpoint 路徑規則](#10-checkpoint-路徑規則)
11. [結果查看路徑](#11-結果查看路徑)
12. [快速工作流](#12-快速工作流)

**Stage 2 — 聯邦多遊戲 RL**
13. [Stage 2 程式碼架構](#13-stage-2-程式碼架構)
14. [Stage 2 設定檔 configs/multigame/](#14-stage-2-設定檔-configsmultigame)
15. [BC 訓練 train_bc.py](#15-bc-訓練-train_bcpy)
16. [FL 訓練 train_multigame.py](#16-fl-訓練-train_multigamepy)
17. [Stage 2 Checkpoint 路徑](#17-stage-2-checkpoint-路徑)
18. [Stage 2 結果查看](#18-stage-2-結果查看)
19. [Stage 2 背景訓練指令](#19-stage-2-背景訓練指令)

---

## 1. 環境設定

```bash
# 啟動 conda 環境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate AI_RL

# 安裝/更新開發依賴
make install          # 等同於 pip install -e ".[dev]"

# 確認環境正確
conda run -n AI_RL python -c "import ai_rl; print(ai_rl.__file__)"
```

**環境位置**

| 環境名稱 | 路徑 |
|---------|------|
| `AI_RL`（使用中） | `/home/yiliang/miniconda3/envs/AI_RL` |
| `chiller_rl`（舊，備用） | `/home/yiliang/miniconda3/envs/chiller_rl` |

---

## 2. 專案根目錄結構

```
/home/yiliang/liang/AI_RL/
├── src/ai_rl/              # 套件原始碼
├── scripts/                # 訓練、評估、錄影入口腳本
├── configs/mspacman/       # 實驗 YAML 設定檔
├── checkpoints/mspacman/   # 模型檢查點（.zip）
├── runs/mspacman/          # TensorBoard 日誌 + 評估紀錄
├── videos/mspacman/        # 錄製的遊戲影片（.mp4）
├── tests/                  # pytest 測試套件
├── notebooks/              # 分析/可視化 notebook
├── Makefile                # 快速指令
├── pyproject.toml          # 套件設定 & 依賴
├── CLAUDE.md               # 開發規範（給 Claude Code 參考）
└── exp1_remaining.log      # 最近一次批量訓練的日誌
```

---

## 3. 程式碼架構 src/ai_rl/

```
src/ai_rl/
├── agents/
│   └── aux_dqn.py          # AuxDQN：DQN + 鬼魂方向輔助任務
│                           #   AuxReplayBuffer / AuxCnnPolicy / AuxDQN
│
├── envs/
│   ├── mspacman.py         # 環境工廠（預處理、獎勵塑造、影片錄製）
│   │                       #   make_mspacman_env() / make_mspacman_vec_env()
│   │                       #   RewardShapingWrapper / build_shaping()
│   └── ghost_labels.py     # ALE RAM 解析、鬼魂方向 label
│                           #   compute_ghost_directions() / ALERAMWrapper
│
├── models/
│   ├── atari_cnn.py        # MsPacmanCNN：Mnih 2015 三層 CNN（幀當 channel）
│   └── temporal_cnn.py     # TemporalCNNEncoder：逐幀 CNN + GRU 時序編碼器
│
└── utils/
    └── training.py         # 設定類、enum、設定載入
                            #   ExperimentConfig / DQNConfig / PPOConfig
                            #   Algorithm / Encoder / GhostAuxConfig
                            #   load_experiment_config()
```

### 模型架構對照

| 模型 | 輸入 | 架構 | 輸出 | 參數量 |
|------|------|------|------|--------|
| `MsPacmanCNN` | (B,4,84,84) | Conv×3 → Flatten → Linear | (B,512) | ~1.68M |
| `TemporalCNNEncoder` | (B,4,84,84) | CNN/frame → Project → GRU → Linear | (B,512) | ~3.16M |

---

## 4. 設定檔 configs/

### base.yaml（共享超參數）

**路徑**：`configs/mspacman/base.yaml`

所有實驗的預設值，實驗 YAML 只需覆蓋差異部分。

| 欄位 | 預設值 | 說明 |
|------|--------|------|
| `algorithm` | `dqn` | 演算法（dqn / ppo） |
| `encoder` | `temporal_gru` | 編碼器（mnih2015 / temporal_gru） |
| `n_stack` | `4` | 幀堆疊數 |
| `total_timesteps` | `10000000` | 總訓練步數（10M） |
| `eval_freq` | `100000` | 每隔多少步評估一次 |
| `checkpoint_freq` | `500000` | 每隔多少步存一個檢查點 |
| `dqn.buffer_size` | `300000` | Replay Buffer 大小 |
| `dqn.learning_rate` | `0.0001` | 學習率 |
| `dqn.exploration_fraction` | `0.1` | epsilon 衰減比例（前 10% steps） |
| `dqn.exploration_final_eps` | `0.05` | epsilon 最終值 |
| `ghost_aux.enabled` | `true` | 開啟鬼魂方向輔助任務 |
| `ghost_aux.alpha` | `0.1` | 輔助 loss 權重 |

---

### exp1_reward_shaping.yaml（獎勵塑造實驗）

**路徑**：`configs/mspacman/exp1_reward_shaping.yaml`

| 組別 | 實驗名稱 | death_penalty | ghost_bonus | 說明 |
|------|---------|---------------|-------------|------|
| `A` | `exp1_A_baseline` | 0 | 0 | 純 ALE 原始 reward |
| `B` | `exp1_B_death_penalty` | **-20** | 0 | 死亡懲罰 |
| `C` | `exp1_C_ghost_bonus` | 0 | **+50** | 吃鬼獎勵 |
| `D` | `exp1_D_combined` | **-20** | **+50** | 兩者合併 |

> Reward 觸發邏輯：raw reward ≥ 150 視為吃鬼（最小吃鬼分 200 > 豆子最大分 80）

---

### exp2_frame_stack.yaml（幀堆疊消融實驗）

**路徑**：`configs/mspacman/exp2_frame_stack.yaml`

| 組別 | 實驗名稱 | n_stack | 說明 |
|------|---------|---------|------|
| `A` | `exp2_A_stack1` | 1 | 無時序資訊 |
| `B` | `exp2_B_stack4` | 4 | 標準設定 |
| `C` | `exp2_C_stack8` | 8 | 更長記憶 |

---

### exp3_algo_compare.yaml（演算法比較）

**路徑**：`configs/mspacman/exp3_algo_compare.yaml`

| 組別 | 實驗名稱 | algorithm | num_envs | 說明 |
|------|---------|----------|----------|------|
| `A` | `exp3_A_dqn` | dqn | 1 | Off-policy |
| `B` | `exp3_B_ppo` | ppo | 8 | On-policy，平行環境 |

---

## 5. 常用 make 指令

```bash
make install      # pip install -e ".[dev]"：安裝套件（開發模式）
make format       # ruff format .：程式碼格式化
make lint         # ruff check . --fix：linting + 自動修正
make typecheck    # mypy src/：靜態型別檢查
make test         # pytest -m "not slow"：快速測試（跳過慢測試）
make test-all     # pytest：完整測試（含慢測試）
make clean        # 清除 __pycache__、.egg-info、build 快取
```

---

## 6. 訓練腳本 train_mspacman.py

**路徑**：`scripts/train_mspacman.py`

```bash
python scripts/train_mspacman.py \
    --experiment <實驗名稱> \
    --group <組別> \
    --seed <種子> \
    [--total-timesteps <步數>] \
    [--config-dir <設定目錄>]
```

### 參數說明

| 參數 | 必填 | 預設值 | 說明 |
|------|------|--------|------|
| `--experiment` | ✅ | — | `exp1_reward_shaping` / `exp2_frame_stack` / `exp3_algo_compare` |
| `--group` | ✅ | — | `A` / `B` / `C` / `D` |
| `--seed` | | 42 | 隨機種子（建議：42 / 123 / 777） |
| `--total-timesteps` | | 從 YAML 讀取 | 覆蓋訓練步數，用於煙測試 |
| `--config-dir` | | `configs/mspacman` | YAML 設定檔目錄 |

### 範例

```bash
# 煙測試（5000 步，快速驗證）
python scripts/train_mspacman.py --experiment exp1_reward_shaping --group A --seed 42 --total-timesteps 5000

# 正式訓練（10M 步）
python scripts/train_mspacman.py --experiment exp1_reward_shaping --group B --seed 123

# 跑 exp2 幀堆疊實驗
python scripts/train_mspacman.py --experiment exp2_frame_stack --group C --seed 42

# 跑 exp3 PPO
python scripts/train_mspacman.py --experiment exp3_algo_compare --group B --seed 42
```

### 輸出路徑

```
checkpoints/mspacman/{experiment_name}_seed{seed}/
    best_model.zip          ← 評估期間最高分
    final_model.zip         ← 訓練結束時
    model_{N}_steps.zip     ← 定期檢查點（每 500k steps）

runs/mspacman/{experiment_name}_seed{seed}/
    eval/evaluations.npz    ← 評估數據（numpy）
    events.out.tfevents.*   ← TensorBoard 日誌
```

---

## 7. 評估腳本 eval_mspacman.py

**路徑**：`scripts/eval_mspacman.py`

```bash
python scripts/eval_mspacman.py \
    --model-path <模型.zip> \
    --experiment <實驗名稱> \
    --group <組別> \
    [--n-episodes 10] \
    [--seed 42] \
    [--video-dir <影片輸出目錄>] \
    [--output-dir <JSON 輸出目錄>]
```

### 參數說明

| 參數 | 必填 | 預設值 | 說明 |
|------|------|--------|------|
| `--model-path` | ✅ | — | 模型 .zip 檔路徑 |
| `--experiment` | ✅ | — | 實驗名稱 |
| `--group` | ✅ | — | 組別（用於載入 reward shaping 設定） |
| `--n-episodes` | | 10 | 評估局數 |
| `--seed` | | 42 | 隨機種子 |
| `--video-dir` | | 不錄影 | 影片輸出目錄（每局都錄） |
| `--output-dir` | | 不輸出 | JSON 結果輸出目錄 |

### 範例

```bash
# 評估 Exp1-B 最佳模型，跑 20 局
python scripts/eval_mspacman.py \
    --model-path checkpoints/mspacman/exp1_B_death_penalty_seed42/best_model.zip \
    --experiment exp1_reward_shaping --group B \
    --n-episodes 20

# 評估並同時錄製影片
python scripts/eval_mspacman.py \
    --model-path checkpoints/mspacman/exp1_A_baseline_seed777/best_model.zip \
    --experiment exp1_reward_shaping --group A \
    --n-episodes 5 \
    --video-dir videos/eval_A_777
```

---

## 8. 錄製影片 record_gameplay.py

**路徑**：`scripts/record_gameplay.py`

```bash
# 錄製指定 variant + seed 的 N 局影片
python scripts/record_gameplay.py \
    --group <A/B/C/D> \
    --seed <42/123/777> \
    [--checkpoint best_model] \
    [--episodes 3]

# 列出可用檢查點
python scripts/record_gameplay.py --list-checkpoints --group B --seed 42
```

### 參數說明

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--group` | `B` | 實驗組別（A/B/C/D） |
| `--seed` | `42` | 種子 |
| `--checkpoint` | `best_model` | 檢查點名稱（不含 .zip）|
| `--episodes` | `3` | 錄製局數 |
| `--output-dir` | `videos/mspacman` | 輸出目錄 |
| `--list-checkpoints` | — | 列出可用檢查點後退出 |

### Variant 對照表

| `--group` | 實驗名稱 | death_penalty | ghost_bonus |
|-----------|---------|---------------|-------------|
| `A` | exp1_A_baseline | 0 | 0 |
| `B` | exp1_B_death_penalty | -20 | 0 |
| `C` | exp1_C_ghost_bonus | 0 | +50 |
| `D` | exp1_D_combined | -20 | +50 |

### 範例

```bash
# 錄製 Exp1-B seed42 最佳模型 3 局
python scripts/record_gameplay.py --group B --seed 42 --episodes 3

# 查看中間訓練階段（500k steps）的遊玩效果
python scripts/record_gameplay.py --group A --seed 777 --checkpoint model_500000_steps --episodes 1

# 列出 Exp1-D seed123 的所有可用檢查點
python scripts/record_gameplay.py --list-checkpoints --group D --seed 123
```

### 影片輸出路徑

```
videos/mspacman/{experiment_name}_seed{seed}/{checkpoint}/
    rl-video-episode-0.mp4
    rl-video-episode-1.mp4
    rl-video-episode-2.mp4
```

> **Windows 存取路徑**：`\\wsl$\Ubuntu\home\yiliang\liang\AI_RL\videos\mspacman\`

---

## 9. 批量訓練 run_exp1_remaining.sh

**路徑**：`scripts/run_exp1_remaining.sh`

順序跑 Exp1 的 B / C / D 組，每組 3 seeds（共 9 次訓練）。

```bash
# 直接執行（前景，終端會佔用）
bash scripts/run_exp1_remaining.sh

# 在 tmux 背景執行（推薦）
tmux new-session -d -s rl_exp1 "bash scripts/run_exp1_remaining.sh"

# 監看日誌
tail -f exp1_remaining.log

# 查看進度摘要（只顯示開始/結束行）
grep -E "Starting|Finished|complete" exp1_remaining.log
```

### tmux 常用操作

```bash
tmux ls                        # 列出所有 session
tmux attach -t rl_exp1         # 進入 rl_exp1 session
# Ctrl+B, D                    # 離開 session（不中斷）
tmux kill-session -t rl_exp1   # 終止 session（中斷訓練）
```

---

## 10. Checkpoint 路徑規則

**根目錄**：`checkpoints/mspacman/`

### 命名規則

```
checkpoints/mspacman/{experiment_name}_seed{seed}/
```

### 每個目錄內的檔案

```
best_model.zip              ← EvalCallback 期間最高平均分
final_model.zip             ← 訓練結束時儲存
model_500000_steps.zip      ← 定期檢查點（每 500k steps，共 20 個）
model_1000000_steps.zip
model_1500000_steps.zip
...
model_10000000_steps.zip
```

### 現有訓練結果（Exp 1，1M steps）

| Variant | Seed | 平均 eval reward | 路徑 |
|---------|------|-----------------|------|
| A Baseline | 42 | 574 | `exp1_A_baseline_seed42/` |
| A Baseline | 123 | 214 | `exp1_A_baseline_seed123/` |
| A Baseline | 777 | 700 | `exp1_A_baseline_seed777/` |
| B Death -20 | 42 | 497 | `exp1_B_death_penalty_seed42/` |
| B Death -20 | 123 | 686 | `exp1_B_death_penalty_seed123/` |
| B Death -20 | 777 | 462 | `exp1_B_death_penalty_seed777/` |
| C Ghost +50 | 42 | 90 | `exp1_C_ghost_bonus_seed42/` |
| C Ghost +50 | 123 | 423 | `exp1_C_ghost_bonus_seed123/` |
| C Ghost +50 | 777 | 706 | `exp1_C_ghost_bonus_seed777/` |
| D Combined | 42 | 223 | `exp1_D_combined_seed42/` |
| D Combined | 123 | 260 | `exp1_D_combined_seed123/` |
| D Combined | 777 | 610 | `exp1_D_combined_seed777/` |

> **注意**：以上為 1M steps 結果。新架構（TemporalGRU + GhostAux）訓練為 10M steps。

---

## 11. 結果查看路徑

### TensorBoard 日誌

**根目錄**：`runs/mspacman/`

```bash
# 啟動 TensorBoard（查看所有實驗）
tensorboard --logdir runs/mspacman

# 只看特定實驗
tensorboard --logdir runs/mspacman/exp1_B_death_penalty_seed42
```

**目錄結構**：
```
runs/mspacman/{experiment_name}_seed{seed}/
    eval/
        evaluations.npz     ← 評估 reward/length（numpy）
    events.out.tfevents.*   ← TensorBoard 事件
```

### 讀取 evaluations.npz

```python
import numpy as np
d = np.load("runs/mspacman/exp1_B_death_penalty_seed42/eval/evaluations.npz")
# d['results']    → shape (n_evals, n_episodes)，每次 eval 的 episode rewards
# d['timesteps']  → 各 eval 對應的 timestep
print(f"最終 eval 平均分: {d['results'][-1].mean():.1f}")
```

### 批量讀取所有實驗結果

```python
import numpy as np, glob, os

for path in sorted(glob.glob("runs/mspacman/exp1_*/eval/evaluations.npz")):
    exp = os.path.basename(os.path.dirname(os.path.dirname(path)))
    d = np.load(path)
    final_mean = d['results'][-1].mean()
    print(f"{exp}: {final_mean:.1f}")
```

### 影片路徑

```
videos/mspacman/{experiment_name}_seed{seed}/{checkpoint}/
    rl-video-episode-0.mp4
    rl-video-episode-1.mp4
    ...
```

---

## 12. 快速工作流

### 煙測試（驗證程式碼改動）

```bash
conda activate AI_RL
python scripts/train_mspacman.py \
    --experiment exp1_reward_shaping --group A --seed 42 \
    --total-timesteps 3000
```

### 單次完整訓練（10M steps，約 8.5 小時）

```bash
# 前景執行
python scripts/train_mspacman.py --experiment exp1_reward_shaping --group B --seed 42

# tmux 背景執行
tmux new-session -d -s train_b42 \
    "conda run -n AI_RL python scripts/train_mspacman.py \
     --experiment exp1_reward_shaping --group B --seed 42 \
     2>&1 | tee logs/b42.log"
```

### 錄製並觀看遊玩效果

```bash
# 錄製 3 局
python scripts/record_gameplay.py --group B --seed 42 --episodes 3

# 在 Windows 檔案總管開啟
# \\wsl$\Ubuntu\home\yiliang\liang\AI_RL\videos\mspacman\
```

### 比較各實驗最終分數

```bash
python3 -c "
import numpy as np, glob, os
base = 'runs/mspacman'
groups = {}
for path in sorted(glob.glob(f'{base}/exp1_*/eval/evaluations.npz')):
    exp = os.path.basename(os.path.dirname(os.path.dirname(path)))
    variant = exp.rsplit('_seed', 1)[0]
    d = np.load(path)
    groups.setdefault(variant, []).append(d['results'][-1].mean())
for v, vals in sorted(groups.items()):
    print(f'{v}: {np.mean(vals):.1f} ± {np.std(vals):.1f}')
"
```

### 代碼改動後的標準流程

```bash
make format       # 格式化
make lint         # 檢查
make typecheck    # 型別檢查
make test         # 快速測試
# 煙測試
python scripts/train_mspacman.py --experiment exp1_reward_shaping --group A --seed 42 --total-timesteps 3000
```

---

---

---

# Stage 2 — 聯邦多遊戲 RL

---

## 13. Stage 2 程式碼架構

```
src/ai_rl/
├── agents/
│   ├── aux_dqn.py          # Stage 1：AuxDQN
│   ├── bc_trainer.py       # BC 訓練器（BCTrainer / BCModel）
│   └── fed_dqn.py          # Stage 2：FedDuelingDQN
│                           #   get_encoder_weights() / set_encoder_weights()
│
├── envs/
│   ├── mspacman.py         # Stage 1 環境工廠（MsPacman 專用）
│   └── atari.py            # Stage 2 通用環境工廠
│                           #   make_atari_env() / make_atari_vec_env()
│
├── fl/
│   ├── aggregator.py       # FedAvg 聚合
│                           #   fed_avg() / weighted_fed_avg()
│   └── config.py           # FL 設定 Pydantic 模型
│                           #   FLConfig / GameClientConfig / EncoderInit
│                           #   load_fl_config()
│
├── models/
│   ├── atari_cnn.py        # MsPacmanCNN（共享 encoder）
│   ├── temporal_cnn.py     # TemporalCNNEncoder（Stage 1 用）
│   └── dueling_head.py     # Stage 2：Dueling 架構
│                           #   DuelingQNetwork / DuelingCnnPolicy
│
└── utils/
    ├── training.py         # Stage 1 設定 + load_pretrained_encoder()
    ├── pretrained.py       # extract_sb3_cnn_weights() / extract_cleanrl_cnn_weights()
    └── jat_dataset.py      # JAT dataset loader（BC 訓練用）
```

### Stage 2 模型架構

```
共享 CNN Encoder（FedAvg 聚合對象）:
  (4, 84, 84) → Conv32→Conv64→Conv64 → Flatten → Linear(512) → (512,)

Per-Game Dueling Head（各遊戲獨立，不聚合）:
  Value Stream:     Linear(512→256) → ReLU → Linear(256→1)
  Advantage Stream: Linear(512→256) → ReLU → Linear(256→|A_i|)
  Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
```

| 遊戲 | Action Space | Advantage 輸出維度 |
|------|-------------|-------------------|
| MsPacman | Discrete(9) | 9 |
| Qbert | Discrete(6) | 6 |
| Venture | Discrete(18) | 18 |

---

## 14. Stage 2 設定檔 configs/multigame/

**根目錄**：`configs/multigame/`

```
configs/multigame/
├── base.yaml               # 所有 FL 實驗共用超參數
├── exp1_fl_baseline.yaml   # Exp1：FL vs No-FL（2 groups）
├── exp2_init_compare.yaml  # Exp2：初始化比較（3 groups）★核心實驗
└── exp3_agg_freq.yaml      # Exp3：聚合頻率消融（3 groups）
```

### base.yaml 關鍵欄位

| 欄位 | 預設值 | 說明 |
|------|--------|------|
| `agg_freq` | `10000` | 每隔多少 steps 執行一次 FedAvg |
| `total_timesteps` | `1000000` | 每個 client 的總訓練步數（1M） |
| `eval_freq` | `50000` | 評估頻率 |
| `checkpoint_freq` | `200000` | 檢查點頻率 |
| `dqn.buffer_size` | `50000` | Replay buffer（×3 clients ≈ 4.2 GB RAM）|
| `dqn.exploration_final_eps` | `0.05` | epsilon 最終值 |

### 實驗對照表

**Exp 1（FL vs No-FL）**

| Group | 說明 | agg_freq |
|-------|------|----------|
| A | No-FL（僅末尾聚合一次） | 1,000,000 |
| B | 標準 FL | 10,000 |

**Exp 2（初始化比較）★**

| Group | CNN encoder 初始化 | MsPacman | Qbert | Venture |
|-------|------------------|---------|-------|---------|
| A | Random | — | — | — |
| B | Pretrained | `data/pretrained_weights/mspacman_cnn.pt` | `data/pretrained_weights/qbert_cnn.pt` | random |
| C | BC kickstart | `data/bc_weights/mspacman_cnn.pt` | `data/bc_weights/qbert_cnn.pt` | `data/bc_weights/venture_cnn.pt` |

**Exp 3（聚合頻率）**

| Group | agg_freq |
|-------|----------|
| A | 5,000（高頻） |
| B | 10,000（預設） |
| C | 50,000（低頻） |

---

## 15. BC 訓練 train_bc.py

**路徑**：`scripts/train_bc.py`

> ⚠️ Exp2-C 依賴此步驟。需在 Stage 2 Exp2-C 訓練前先跑完。

```bash
python scripts/train_bc.py \
    [--game {mspacman,qbert,venture,all}] \
    [--epochs 50] \
    [--batch-size 256] \
    [--lr 1e-3] \
    [--data-dir data]
```

### 參數說明

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--game` | `all` | 要訓練的遊戲（或 all） |
| `--epochs` | `50` | 最大訓練 epochs |
| `--patience` | `10` | Early stopping patience |
| `--batch-size` | `256` | Batch size |
| `--lr` | `1e-3` | Adam 學習率 |
| `--features-dim` | `512` | CNN 輸出維度（需與 Stage 2 一致）|
| `--max-episodes` | `None` | 限制 episodes 數（debug 用） |

### 輸出路徑

```
data/bc_weights/
    mspacman_cnn.pt     ← BC 訓練後的 CNN encoder 權重
    qbert_cnn.pt
    venture_cnn.pt
    bc_results.json     ← 各遊戲 val accuracy 摘要
```

### 驗證 BC 結果

```bash
cat data/bc_weights/bc_results.json
# 預期：各遊戲 best_val_acc >= 0.60 為合格 warm-start
```

---

## 16. FL 訓練 train_multigame.py

**路徑**：`scripts/train_multigame.py`

```bash
python scripts/train_multigame.py \
    --experiment <實驗名稱> \
    --group <組別> \
    --seed <種子> \
    [--total-timesteps <步數>] \
    [--config-dir configs/multigame]
```

### 參數說明

| 參數 | 必填 | 預設值 | 說明 |
|------|------|--------|------|
| `--experiment` | ✅ | — | `exp1_fl_baseline` / `exp2_init_compare` / `exp3_agg_freq` |
| `--group` | ✅ | — | `A` / `B` / `C` |
| `--seed` | | `42` | 隨機種子（42 / 123 / 777）|
| `--total-timesteps` | | 從 YAML 讀取 | 覆蓋步數（煙測試用） |
| `--config-dir` | | `configs/multigame` | YAML 設定目錄 |

### 範例

```bash
# 煙測試（5k steps，快速驗證流程）
python scripts/train_multigame.py \
    --experiment exp1_fl_baseline --group B --seed 42 \
    --total-timesteps 5000

# Exp1-B 正式訓練（1M steps，三遊戲各跑，共約 3-4 小時）
python scripts/train_multigame.py \
    --experiment exp1_fl_baseline --group B --seed 42

# Exp2-C（BC init，需先跑完 train_bc.py）
python scripts/train_multigame.py \
    --experiment exp2_init_compare --group C --seed 42
```

### 輸出路徑

```
checkpoints/multigame/{experiment_name}_seed{seed}/
    ALE_MsPacman_v5_step200000.zip
    ALE_MsPacman_v5_final.zip
    ALE_Qbert_v5_final.zip
    ALE_Venture_v5_final.zip

runs/multigame/{experiment_name}_seed{seed}_{game}/
    events.out.tfevents.*   ← TensorBoard 日誌（每個遊戲獨立）
```

---

## 17. Stage 2 Checkpoint 路徑

**根目錄**：`checkpoints/multigame/`

```
checkpoints/multigame/{experiment_name}_seed{seed}/
    ALE_MsPacman_v5_step{N}.zip     ← 定期檢查點（每 200k steps）
    ALE_MsPacman_v5_final.zip       ← 訓練結束
    ALE_Qbert_v5_step{N}.zip
    ALE_Qbert_v5_final.zip
    ALE_Venture_v5_step{N}.zip
    ALE_Venture_v5_final.zip
```

---

## 18. Stage 2 結果查看

### TensorBoard

```bash
# 查看所有 FL 實驗
tensorboard --logdir runs/multigame

# 只看 Exp1 比較（A vs B）
tensorboard --logdir runs/multigame \
    --samples_per_plugin scalars=500
```

### 比較各 FL 實驗結果

```python
import numpy as np, glob, os

# 讀取所有 Stage 2 eval 結果
for path in sorted(glob.glob("runs/multigame/*/eval/evaluations.npz")):
    exp = path.split("/")[2]
    d = np.load(path)
    final = d["results"][-1].mean()
    print(f"{exp}: {final:.1f}")
```

### 查看 FedAvg 是否有效（各遊戲分數趨勢）

```bash
tensorboard --logdir runs/multigame \
    --port 6007  # 避免與 Stage 1（預設 6006）衝突
```

---

## 19. Stage 2 背景訓練指令

> 所有指令均使用 tmux 背景執行，可安全關閉終端。
> 監看日誌：`tail -f <log_file>` 或 `tmux attach -t <session_name>`

---

### Step 0：先跑 BC 訓練（Exp2-C 前置條件）

```bash
tmux new-session -d -s bc_train \
    "conda run -n AI_RL \
     python scripts/train_bc.py --game all \
     2>&1 | tee logs/bc_train.log"

# 監看進度
tail -f logs/bc_train.log

# 確認結果（預期 val_acc >= 0.60）
cat data/bc_weights/bc_results.json
```

---

### Exp 1：FL vs No-FL（6 runs）

```bash
# Group A — No-FL，3 seeds
for seed in 42 123 777; do
tmux new-session -d -s "exp1_A_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp1_fl_baseline --group A --seed ${seed} \
     2>&1 | tee logs/exp1_A_seed${seed}.log"
done

# Group B — FL 10k，3 seeds
for seed in 42 123 777; do
tmux new-session -d -s "exp1_B_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp1_fl_baseline --group B --seed ${seed} \
     2>&1 | tee logs/exp1_B_seed${seed}.log"
done
```

> ⚠️ RTX 3060 單卡：建議一次只跑一個 session（A/B 各一個 seed），
> 下一個 session 等前一個結束後再啟動，避免 GPU OOM。

---

### Exp 2：初始化比較（9 runs）

```bash
# Group A — Random init
for seed in 42 123 777; do
tmux new-session -d -s "exp2_A_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp2_init_compare --group A --seed ${seed} \
     2>&1 | tee logs/exp2_A_seed${seed}.log"
done

# Group B — Pretrained init
for seed in 42 123 777; do
tmux new-session -d -s "exp2_B_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp2_init_compare --group B --seed ${seed} \
     2>&1 | tee logs/exp2_B_seed${seed}.log"
done

# Group C — BC init（需先完成 bc_train session）
for seed in 42 123 777; do
tmux new-session -d -s "exp2_C_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp2_init_compare --group C --seed ${seed} \
     2>&1 | tee logs/exp2_C_seed${seed}.log"
done
```

---

### Exp 3：聚合頻率消融（9 runs）

```bash
for group in A B C; do
for seed in 42 123 777; do
tmux new-session -d -s "exp3_${group}_s${seed}" \
    "conda run -n AI_RL \
     python scripts/train_multigame.py \
     --experiment exp3_agg_freq --group ${group} --seed ${seed} \
     2>&1 | tee logs/exp3_${group}_seed${seed}.log"
done
done
```

---

### tmux 管理指令

```bash
tmux ls                             # 列出所有進行中的 session
tmux attach -t exp1_B_s42           # 進入指定 session 查看即時輸出
# Ctrl+B, D                         # 離開 session（不中斷）
tmux kill-session -t exp1_B_s42     # 終止指定 session

# 查看所有 Stage 2 session
tmux ls | grep "exp[123]"

# 一次終止所有 Stage 2 session（慎用）
tmux ls | grep -E "exp[123]|bc_train" | cut -d: -f1 | xargs -I{} tmux kill-session -t {}
```

---

### 快速確認各 session 狀態

```bash
# 查看所有 log 的最新一行（判斷是否還在跑）
tail -n 1 logs/exp1_*.log logs/exp2_*.log logs/exp3_*.log 2>/dev/null

# 查看已完成的（有 "Saved →" 字樣）
grep "Saved →" logs/*.log 2>/dev/null | grep "final"
```

---

### 建立 logs 目錄（第一次執行前）

```bash
mkdir -p logs
```

---

*最後更新：2026-05-17*
