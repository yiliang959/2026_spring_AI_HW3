# Federated Multi-Game Reinforcement Learning Experiment

## Research Question

> 視覺結構相似的 Atari 遊戲，能否透過 Federated Learning 聚合底層感知能力，
> 同時保留各遊戲的個別策略？
> 不同的 CNN Encoder 初始化方式（隨機、Pretrained、BC）如何影響 FL 的收斂速度與最終表現？

---

## 1. Game Selection

| Client | Game | Environment ID | Action Space | 共同特徵 |
|--------|------|---------------|-------------|---------|
| Client 1 | **MsPacman** | `ALE/MsPacman-v5` | Discrete(9) | 迷宮移動、收集物品、躲避敵人 |
| Client 2 | **Qbert** | `ALE/Qbert-v5` | Discrete(6) | 格子式移動、躲避敵人、目標導向 |
| Client 3 | **Venture** | `ALE/Venture-v5` | Discrete(18) | 迷宮探索、敵人追逐、收集獎勵 |

**選擇理由**：三款遊戲共享「在有限空間移動、躲避或消滅敵人、收集獎勵」的核心結構，
視覺上均為俯視或斜視 2D 畫面，有助於 CNN 底層特徵共享。

> ⚠️ Action space 各不相同，FL 聚合只針對**共享 CNN Encoder**，
> 上層 Policy Head 各遊戲獨立，不進行聚合。

---

## 2. Architecture

### Dueling DQN with Shared CNN Encoder

```
Shared CNN Encoder（FL 聚合對象）:
  Input: (84, 84, 4)
  → Conv2d(32, kernel=8, stride=4) + ReLU
  → Conv2d(64, kernel=4, stride=2) + ReLU
  → Conv2d(64, kernel=3, stride=1) + ReLU
  → Flatten → Linear(512) + ReLU
  → Feature Vector: (512,)

Per-Game Dueling Head（各遊戲獨立，不聚合）:
  Value Stream:     Linear(512→256) → Linear(256→1)
  Advantage Stream: Linear(512→256) → Linear(256→|A_i|)
  Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
```

**採用 Dueling DQN 原因**：
- 分開學習 state value V(s) 和 action advantage A(s,a)
- 對「不動也沒差」的狀態不會亂給 action 高分
- 緩解 MsPacman 的保守 degenerate policy 問題

**採用 n-step return（n=3）**：
- 讓 agent 往前看 3 步的累積 reward
- 緩解延遲獎勵問題（例如吃大力丸後幾步才吃到鬼）

---

## 3. Federated Learning Architecture

```
每 K=10,000 steps 進行一輪聚合：

Client 1 (MsPacman) ──┐
Client 2 (Qbert)    ──┼──→ FedAvg 聚合 CNN Encoder → 分發回各 Client
Client 3 (Venture)  ──┘

聚合對象：CNN Encoder 所有層的 weights + biases
不聚合：各遊戲的 Dueling Head（policy-specific）
```

**FedAvg 聚合方式**：
```python
# 對 CNN encoder 做簡單平均
global_encoder_weights = mean(
    client1_encoder, client2_encoder, client3_encoder
)
# 各 client 載入 global encoder，繼續訓練自己的 policy head
```

> **為何只聚合 CNN Encoder？**
> CNN 底層學習視覺特徵（邊緣、物體位置、移動方向），在三款遊戲間有共通性。
> Policy Head 學習的是遊戲特定的決策策略，聚合反而有害。

---

## 4. Pretrained Model Sources

三個遊戲的 pretrained model 來源：

| Game | 來源 | 訓練量 | 取得方式 | 狀態 |
|------|------|--------|---------|------|
| MsPacman | `sb3/dqn-MsPacmanNoFrameskip-v4`（SB3 官方）| 10M steps | HuggingFace 直接下載 | ✅ 可用 |
| Qbert | Bitdefender pretrained agents | 多 seed，高品質 | 獨立頁面下載 | ✅ 可用 |
| Venture | 無現成 pretrained model | — | — | ⚠️ 需自行 warm-start |

> ⚠️ **架構不相容處理**：SB3 官方 pretrained 為標準 DQN `CnnPolicy`，
> 需手動抽出 CNN 層的 weights，移植到 Dueling DQN 的 encoder 部分。
> Policy Head 從頭隨機初始化。

> ⚠️ **版本差異**：SB3 官方為 `NoFrameskip-v4`，本實驗使用 `ALE/v5`，
> preprocessing 略有不同，需確認 observation normalization 一致後再使用。

> ⚠️ **Venture warm-start 方案**：
> 先以隨機初始化跑 300k steps，以此作為 Venture 的 pretrained 起點，
> 並在報告中說明此限制。

---

## 5. Preprocessing Pipeline

| Step | Operation | Output Shape |
|------|-----------|-------------|
| 1 | 灰階化 | `(210, 160, 1)` |
| 2 | Resize | `(84, 84, 1)` |
| 3 | Frame stacking ×4 | `(84, 84, 4)` |
| 4 | Normalize ÷255.0 → float32 [0,1] | `(84, 84, 4)` |

---

## 6. Environment Parameters

```python
env = gym.make(
    "ALE/[GAME]-v5",
    repeat_action_probability=0.0,  # 關閉隨機重複動作，確保可重現性
    frameskip=4,
)
```

---

## 7. Experiments

### Control Variables
> 除各實驗明確標示的變數外，所有超參數保持一致。
> 每組使用 3 個 random seeds（42, 123, 777），結果以 mean ± std 呈現。

---

### Experiment 1：FL vs No-FL Baseline

**目標**：驗證 FL 聚合是否帶來實質效益

| Group | 設定 |
|-------|------|
| A (No-FL) | 三遊戲各自獨立訓練，隨機初始化，無 FL 聚合 |
| B (FL) | 三遊戲透過 FedAvg 聚合 CNN Encoder，隨機初始化 |

**Metrics**：
- 各遊戲 episode reward（mean ± std）
- 收斂速度（達到 No-FL 最終分數所需 steps）
- CNN encoder 特徵相似度（cosine similarity，聚合前後比較）

---

### Experiment 2：CNN Encoder 初始化方式比較（核心實驗）

**目標**：比較三種初始化方式對 FL 收斂速度與最終表現的影響

| Group | CNN Encoder 初始化 | Policy Head 初始化 |
|-------|------------------|--------------------|
| A | 隨機初始化 | 隨機初始化 |
| B | Pretrained DQN（MsPacman/Qbert/Venture warm-start）| 隨機初始化 |
| C | BC Kickstart（Atari-HEAD 人類示範）| 隨機初始化 |

所有組別均啟用 FL 聚合（K=10,000 steps）。

**Metrics**：
- 學習曲線（reward vs training steps）
- 收斂速度（達到 Group A 最終分數所需 steps）
- BC 組是否繼承人類反應延遲（觀察早期行為模式）
- RL fine-tune 後是否超越 BC 示範的分數上限

**觀察重點**：
> BC 會繼承人類的緩慢反應時間與思考延遲，
> 觀察 RL fine-tune 能否突破這個上限，是本實驗的核心問題之一。

---

### Experiment 3：FL 聚合頻率的影響

**目標**：觀察聚合頻率對學習穩定性的影響

| Group | 聚合頻率 K |
|-------|-----------|
| A | 每 5,000 steps（高頻）|
| B | 每 10,000 steps（預設）|
| C | 每 50,000 steps（低頻）|

**觀察重點**：
- 高頻聚合是否干擾各遊戲個別學習？
- 低頻聚合是否接近 No-FL 效果？

---

### Experiment 4：Reward Shaping（MsPacman 主線）

**目標**：在 FL 框架下，觀察 reward shaping 對保守 vs 積極行為的影響

> ⚠️ 本實驗**關閉 reward clipping**，確保 shaping 數值能實際影響學習。

| Group | Reward Design |
|-------|--------------|
| A | 原始 reward，不修改 |
| B | 死亡額外 −50 |
| C | 吃鬼額外 +50 |
| D | Curriculum：Phase 平滑切換（見下）|

**Curriculum Reward Schedule（Group D）**：

| Phase | Steps | 死亡懲罰 | 吃鬼獎勵 |
|-------|-------|---------|---------|
| 1 | 0–300k | −50 | 0 |
| 2 | 300k–600k | 線性過渡 | 線性過渡 |
| 3 | 600k–1M | 0 | +50 |

> 平滑過渡而非硬切換，降低 catastrophic forgetting 風險。

---

### Experiment 5：Frame Stack Size（MsPacman 主線）

| Group | Frame Stack | Network Input |
|-------|------------|---------------|
| A | ×1（無時間資訊）| `(84, 84, 1)` |
| B | ×4（標準）| `(84, 84, 4)` |
| C | ×8（較長記憶）| `(84, 84, 8)`（需修改 encoder in_channels）|

---

## 8. Behavior Analysis

**方法一：錄製 Episode 影片**
```python
from gymnasium.wrappers import RecordVideo
env = RecordVideo(env, "./videos", episode_trigger=lambda e: e % 100 == 0)
```

**方法二：迷宮停留熱圖（Heatmap）**
記錄 agent 在迷宮各位置的停留頻率，視覺化是否有「躲角落」的 degenerate policy。

**方法三：CNN Feature Visualization**
FL 聚合前後，視覺化 CNN encoder 第一層 activation pattern，
觀察跨遊戲共享特徵是否出現語意對齊。

---

## 9. Training Setup

| Parameter | Value |
|-----------|-------|
| Total Training Steps | 1,000,000 per client |
| Replay Buffer | 300,000 per client（RAM 限制，共約 9 GB）|
| Num Parallel Envs | 8 per client（可從 4 開始）|
| Target Network Update | every 1,000 steps |
| Epsilon Decay | 1.0 → 0.05（前 100k steps 線性衰減）|
| n-step Return | n=3 |
| Optimizer | Adam, lr=1e-4 |
| Batch Size | 32 |
| Discount Factor γ | 0.99 |
| FL Aggregation Frequency | K=10,000 steps |
| Evaluation Frequency | every 50,000 steps（greedy, ε=0）|
| Evaluation Episodes | 10 episodes |
| Random Seeds | 42, 123, 777 |
| Checkpoint Frequency | every 100,000 steps |
| Logging | TensorBoard |
| Framework | PyTorch + Stable-Baselines3 |

### 硬體規格與時間估算

| 項目 | 規格 / 估算 |
|------|-----------|
| GPU | RTX 3060 12GB VRAM ✅ |
| RAM 配置 | 12GB（總 32GB 中分配）|
| Replay Buffer RAM | 300k × 3 clients ≈ 6–9 GB ✅（縮減後可行）|
| 單實驗訓練時間 | 約 6–12 hrs（3 clients 並行）|
| 總訓練時間估算 | 約 3–4 天（含所有實驗組）|
| SSD 空間 | Checkpoint + video 充足（>300GB）✅ |

> ⚠️ Training steps 限制：1M steps 對 Atari 偏少（原始論文 50M），
> 本實驗著重觀察**學習趨勢與 FL 聚合效果**，而非絕對分數。

---

## 10. Expected Observations

- **FL vs No-FL**：FL 組預期收斂更快，但單遊戲絕對分數不一定更高
- **Pretrained 初始化**：預期收斂最快，但可能受版本差異影響
- **BC 初始化**：起步快但繼承人類反應延遲，RL fine-tune 後應超越 BC 上限
- **聚合頻率**：5k 太頻繁可能干擾學習，50k 效果接近 No-FL
- **Reward Shaping**：Curriculum 預期最穩定，但收斂較慢
- **Frame Stack ×8**：不一定優於 ×4，訓練更慢且 input 需調整

---

## 11. Future Work（Ideas）

- 擴大至 10+ 遊戲驗證 FL 的 scalability
- 加入理論分析（convergence bound、linear speedup）
- 與 PopArt（Multi-task RL）做公平比較
- 探討最佳 encoder/head 分割點（共享多少層最好？）
- 異質聚合權重（表現好的 client 給更高的聚合權重）

---

## 12. References

- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Wang, Z., et al. (2016). Dueling Network Architectures for Deep Reinforcement Learning. *ICML*.
- McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*. (FedAvg)
- Hessel, M., et al. (2018). Rainbow: Combining Improvements in Deep Reinforcement Learning. *AAAI*.
- Parisotto, E., et al. (2016). Actor-Mimic: Deep Multitask and Transfer Reinforcement Learning. *ICLR*.
- Xiong, G., et al. (2024). On the Linear Speedup of Personalized Federated Reinforcement Learning with Shared Representations. *arXiv:2411.15014*.
- Raffin, A., et al. (2021). Stable-Baselines3. *JMLR*, 22(268), 1–8.
- SB3 Pretrained MsPacman: https://huggingface.co/sb3/dqn-MsPacmanNoFrameskip-v4
- Bitdefender Pretrained Atari Agents: https://bit-ml.github.io/blog/post/pretrained-atari-agents/
- Gymnasium Documentation: https://gymnasium.farama.org/
- Atari-HEAD Dataset: https://github.com/corgiTrax/Arcade-Learning-Environment
