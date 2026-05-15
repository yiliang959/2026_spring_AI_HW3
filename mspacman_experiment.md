# MsPacman Reinforcement Learning Experiment

## 1. Environment

- **Task**: `ALE/MsPacman-v5` (Gymnasium)
- **Observation Space**: RGB frame `(210, 160, 3)` → preprocessed to `(84, 84, 4)`
- **Action Space**: Discrete(9) — 上下左右、斜角、不動
- **Reward**: 吃豆子 +10、吃鬼 +200、過關獎勵
- **Episode End**: 三條命用完

### Environment Parameters
```python
env = gym.make(
    "ALE/MsPacman-v5",
    repeat_action_probability=0.0,  # 關閉隨機重複動作，確保可重現性
    frameskip=4,                    # 每個 action 重複執行 4 幀
)
```
> `repeat_action_probability` 預設為 0.25（模擬 Atari 搖桿物理特性），
> 本實驗設為 0.0 以確保實驗結果可重現。

### Preprocessing Pipeline

| Step | Operation | Output Shape |
|------|-----------|-------------|
| 1 | 灰階化 | `(210, 160, 1)` |
| 2 | Resize | `(84, 84, 1)` |
| 3 | Frame stacking ×4 | `(84, 84, 4)` |
| 4 | Normalize `÷ 255.0` → `float32 [0.0, 1.0]` | `(84, 84, 4)` |

> Normalize 說明：原始畫面為 `uint8 [0, 255]`，不正規化會導致梯度不穩定。
> 使用 Stable-Baselines3 時，Atari wrapper 已內建此步驟，無需手動處理。

> Pre-trained CNN 說明：本實驗不使用 ImageNet pre-trained model（如 ResNet）。
> Atari 的像素特徵（位置、移動方向）與自然圖片語義特徵性質不同，
> pre-trained weights 遷移價值極低，從頭訓練三層 CNN 為標準做法。

### Parallel Environments
使用 `gym.make_vec` 並行收集經驗，加速 replay buffer 填充：
```python
envs = gym.make_vec("ALE/MsPacman-v5", num_envs=8)
```
> 建議從 `num_envs=4` 開始，視 RAM 使用量調整（每個 env 約需 1–1.5 GB）。

---

## 2. Method

### Algorithm: DQN (Deep Q-Network)

**Network Architecture**:
```
Input: (84, 84, 4)
→ Conv2d(32, kernel=8, stride=4) + ReLU
→ Conv2d(64, kernel=4, stride=2) + ReLU
→ Conv2d(64, kernel=3, stride=1) + ReLU
→ Flatten
→ Linear(512) + ReLU
→ Linear(9)  ← Q-values for each action
```
> 採用 Mnih et al. (2015) 原始架構，為 Atari 任務的標準設計。

**Key Components**:
- **Replay Buffer**: capacity = 100,000
- **Target Network**: update every 1,000 steps
- **Epsilon-Greedy Exploration**: ε 從 1.0 線性衰減至 0.1（前 100k steps）
- **Optimizer**: Adam, lr = 1e-4
- **Batch Size**: 32
- **Discount Factor (γ)**: 0.99

---

## 3. Experiments

### Research Question
> 在 MsPacman 中，agent 是否會傾向保守存活而非積極得分？
> 如何透過不同設計引導出更好的策略？

### Control Variables
> ⚠️ 除各實驗明確標示的變數之外，所有超參數與設定保持一致。
> 每組實驗使用相同的 3 個 random seeds（42, 123, 777），
> 結果以 **mean ± std** 呈現。

---

### Experiment 1: Reward Shaping

**目標**：觀察不同 reward 設計如何影響 agent 的保守 vs 積極行為

> ⚠️ 本實驗**關閉 reward clipping**，以確保 shaping 數值能實際影響學習。
> （若同時做 reward clipping，所有 reward 都會被壓縮至 ±1，shaping 效果消失）

| Group | Reward Design |
|-------|--------------|
| A (Baseline) | 原始 reward，不修改，不 clip |
| B | 原始 reward + 死亡額外 −50 |
| C | 原始 reward + 吃鬼額外 +50 |
| D | 原始 reward + 死亡 −50 + 吃鬼 +50 |

**Metrics**:
- Episode reward（平均分數）
- 每局存活步數
- 吃鬼次數
- 死亡次數

---

### Experiment 2: Frame Stack Size

**目標**：觀測時間深度是否影響鬼魂迴避能力

> ⚠️ Frame stack ×8 需同步修改 network input shape：
> `Input: (84, 84, 8)`，Conv2d 第一層 in_channels 改為 8。

| Group | Frame Stack | Network Input |
|-------|------------|---------------|
| A | ×1（無時間資訊）| `(84, 84, 1)` |
| B | ×4（標準設定） | `(84, 84, 4)` |
| C | ×8（較長記憶） | `(84, 84, 8)` |

**Metrics**:
- Episode reward
- 鬼魂碰撞次數（死亡頻率）
- 學習收斂速度

---

### Experiment 3: Algorithm Comparison（Optional）

**目標**：比較 on-policy vs off-policy 在此任務的行為差異

| Group | Algorithm |
|-------|----------|
| A | DQN |
| B | PPO |

**Metrics**:
- Learning curve（reward vs training steps）
- Sample efficiency（達到相同分數所需步數）

---

## 4. Behavior Analysis

> 本實驗核心問題為「保守 vs 積極」行為，數字 metrics 之外需要直接觀察 agent 行為。

### 方法一：錄製 Episode 影片
```python
from gymnasium.wrappers import RecordVideo
env = RecordVideo(env, video_folder="./videos", episode_trigger=lambda e: e % 100 == 0)
```
每 100 episodes 自動錄製一段，供人工觀察行為模式。

### 方法二：迷宮停留熱圖（Heatmap）
記錄 agent 在迷宮各位置的停留頻率，視覺化是否存在「躲在角落」的 degenerate policy。

---

## 5. Training Setup

| Parameter | Value |
|-----------|-------|
| Total Training Steps | 1,000,000 |
| Num Parallel Envs | 8（建議先從 4 開始）|
| Evaluation Frequency | every 50,000 steps |
| Evaluation Episodes | 10 episodes（greedy policy，ε=0）|
| Random Seeds | 42, 123, 777 |
| Framework | PyTorch + Stable-Baselines3 |
| Checkpoint Frequency | every 100,000 steps |
| Logging | TensorBoard |

> ⚠️ Training steps 限制說明：1M steps 對 Atari 而言偏少（原始論文為 50M），
> 結果可能尚未完全收斂。本實驗著重觀察**學習趨勢與行為差異**，而非絕對分數。

---

## 6. Evaluation Protocol

每次 evaluation（greedy policy，ε=0）：
1. 跑 10 局取平均
2. 記錄：mean reward、std、max reward、mean survival steps
3. 同步錄製 1 段影片供行為觀察

---

## 7. Expected Observations

- Baseline agent 可能陷入**保守 degenerate policy**（躲在角落或繞圈圈）
- Experiment 1-B（死亡懲罰）可能讓 agent 更謹慎，但不一定提升分數
- Experiment 1-C（吃鬼獎勵）應引導出更積極行為，但可能增加死亡率
- Experiment 1-D 預期最高分，但需觀察是否出現 reward 衝突
- Frame stack ×1 預期鬼魂迴避能力最差（無法判斷移動方向）
- Frame stack ×8 不一定優於 ×4（更長 context 不保證更好，且訓練更慢）

---

## 8. References

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Gymnasium Documentation: https://gymnasium.farama.org/
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- Raffin, A., et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR*, 22(268), 1–8.
