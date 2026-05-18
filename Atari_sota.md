# Atari SOTA Survey — MsPacman · Qbert · Venture

> Updated: 2025-05  
> Environment: Atari 2600 / ALE (Arcade Learning Environment)  
> Score 格式：平均分（ALE episode score），非人類世界紀錄格式

---

## 背景：兩種「人類極限」

在 Atari RL 文獻中，「人類分數」有兩個不同的定義，差距極大：

| 類別 | 說明 | 來源 |
|------|------|------|
| **Human Baseline（HB）** | 一位專業測試員練習 2 小時後，20 局平均分數 | Mnih et al., Nature 2015（DQN） |
| **Human World Record（HWR）** | 真人在 Atari 2600 實機上創下的最高歷史紀錄 | Toromanoff et al. 2019 (SABER)；Hafner et al. 2021 |

> ⚠️ Toromanoff et al. (2019) 與 Fan et al. (2022) 均指出：  
> 以 HB 宣稱「超人類表現」是誤導性的——HWR 的中位數是 HB 的約 **44 倍**（4,400%）。

---

## 1. Ms. Pac-Man

### 人類分數

| 類型 | 分數 | 備注 |
|------|------|------|
| Random Policy | 307.3 | ALE baseline（Mnih 2015） |
| Human Baseline (HB) | **6,951.6** | 專業測試員，2h 練習（Mnih 2015） |
| Human World Record (HWR) | **266,360** | 街機版（Abdner Ashman；Twin Galaxies） |

### AI / 電腦極限

| 模型 | 分數 | 年份 | 備注 |
|------|------|------|------|
| DQN | ~2,311 | 2015 | Mnih et al. |
| Rainbow | ~6,283 | 2017 | Hessel et al. |
| IQN | ~6,023 | 2018 | Dabney et al. |
| Agent57 | **7,342** | 2020 | Badia et al.（超越 HB） |
| BBF (Bigger Better Faster) | ~11,573 | 2023 | Schwarzer et al. |
| Maluuba / HRA (Microsoft) | **~250,000** | 2017 | 150 個子 agent，混合獎勵架構；Atari 2600 版本 |

> - Agent57 分數僅**略微**超越 HB（6,951），距 HWR（266,360）仍差距懸殊。  
> - Maluuba（Microsoft 2017）在 Atari 2600 版本達到近完美分數（~999,990 上限），但此為非標準 ALE 評測，不可直接比較。  
> - 標準 ALE 評測下，**HWR 尚未被 AI 超越**。

---

## 2. Q*bert

### 人類分數

| 類型 | 分數 | 備注 |
|------|------|------|
| Random Policy | 163.9 | ALE baseline（Mnih 2015） |
| Human Baseline (HB) | **13,455.0** | 專業測試員（Mnih 2015） |
| Human World Record (HWR) | **2,400,000** | George Leutz，84 小時 48 分鐘；Atari 2600（2013） |

### AI / 電腦極限

| 模型 | 分數 | 年份 | 備注 |
|------|------|------|------|
| DQN | ~10,596 | 2015 | Mnih et al. |
| Rainbow | ~33,818 | 2017 | Hessel et al. |
| R2D2 | ~302,391 | 2018 | Kapturowski et al. |
| Agent57 | ~28,657 | 2020 | Badia et al. |
| GDI | **~351,200** | 2021 | Fan et al.（Fan 2022 survey 數據） |
| LBC (Learnable Behavior Control) | 最高達 **351,200+** | 2023 | 部分種子；Fan et al. 2023 |

> - Rainbow 等模型已超越 HB（13,455）。  
> - **HWR（2,400,000）目前尚無任何 ALE 標準評測超越**。  
> - R2D2 / GDI 在部分 episode 可達 30 萬分，但平均分仍遠低於 HWR。

---

## 3. Venture

### 人類分數

| 類型 | 分數 | 備注 |
|------|------|------|
| Random Policy | 0.0 | ALE baseline（Mnih 2015） |
| Human Baseline (HB) | **1,187.5** | 專業測試員（Mnih 2015） |
| Human World Record (HWR) | **~157,900** | Atari 2600 紀錄（Toromanoff 2019 等文獻引用） |

### AI / 電腦極限

| 模型 | 分數 | 年份 | 備注 |
|------|------|------|------|
| DQN | ~380 | 2015 | 低於 HB |
| Rainbow | ~5,732 | 2017 | 超越 HB |
| MuZero | **~0**（幾乎 random） | 2020 | 完全失敗（Badia et al. 2020 指出） |
| Agent57 | **~1,602** | 2020 | 超越 HB；Badia et al. |
| GDI | ~3,026 | 2021 | Fan et al. |

> - Venture 是著名的「難題」——MuZero 幾乎完全失敗（與 random policy 相當）。  
> - Agent57 是首個穩定超越 HB 的 general agent。  
> - **HWR（~157,900）目前沒有任何標準 ALE agent 接近**。  
> - Tsividis et al. 研究發現：人類玩家幾分鐘內即超越 DDQN，Venture 被列為「人類快速學習」的典型案例。

---

## 總覽比較表

| 遊戲 | Random | Human Baseline | Human World Record | Best AI (ALE avg.) | HWR 是否被超越 |
|------|--------|---------------|-------------------|-------------------|--------------|
| MsPacman | 307 | 6,952 | 266,360 | ~11,573 (BBF) | ❌ 否 |
| Qbert | 164 | 13,455 | 2,400,000 | ~351,200 (GDI/LBC) | ❌ 否 |
| Venture | 0 | 1,188 | ~157,900 | ~5,732 (Rainbow) | ❌ 否 |

---

## 關鍵文獻

| 文獻 | 貢獻 |
|------|------|
| Mnih et al. (2015) — DQN, *Nature* | 確立 Human Baseline 標準；首個 human-level RL agent |
| Toromanoff et al. (2019) — SABER | 引入 Human World Record baseline；指出 HB 嚴重低估人類能力 |
| Badia et al. (2020) — Agent57 | 首個在全 57 款遊戲超越 HB 的 agent |
| Hafner et al. (2021) — DreamerV2 | 同時報告 HB 與 HWR normalized scores |
| Fan et al. (2022) — arXiv:2112.04145 | 系統性指出：仍有 ≥35 款 HWR 未被 AI 超越 |
| Fan et al. (2023) — LBC, arXiv:2305.05239 | 首度宣稱在 24 款遊戲超越 HWR（含部分 Q*bert 成績） |

---

## 附注

- ALE 評測分數為「**平均 episode 分數**」，與真人馬拉松式 world record 的計分條件不同。
- MuZero (Schrittwieser et al. 2020) 在多款遊戲表現極佳，但 Venture 是其著名失敗案例。
- LBC (2023) 是目前宣稱超越最多 HWR 的模型（24/57 遊戲），但 MsPacman、Venture 仍未超越。
