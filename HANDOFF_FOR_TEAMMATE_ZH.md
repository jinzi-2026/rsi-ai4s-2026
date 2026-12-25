# AI4S 2026 后训练挑战赛（`lean_prover`）全版本总结与交接手册

> 给接力队友看的实战交接文档：**所有踩过的坑、真实得分、代码版本、模型 URI、以及下一步最值得做的路线都在这里。**

## 1. 队伍与平台信息

| 项目 | 信息 |
| :--- | :--- |
| 赛事 | 从原子到星辰 · AI4S 后训练挑战赛（`ai4s-2026`） |
| 赛道 | 数学：形式化定理证明（`lean_prover`） |
| 队伍名 / 单位 | **`theuese`**（东南大学） |
| **队伍 ID** | **`t_0524`** |
| 平台地址 | https://rsi-judge.115.zone/#/c/ai4s-2026/ |
| PyTRiO Workspace | `xingyuan (workspace_t3an9zpgeycb)` |
| SwanLab 项目 | `https://swanlab.cn/@xingyuan/rsi-ai4s-2026-lean` |

> **安全提醒**：本仓库**不包含**任何 API Key、队伍令牌（`~/.rsijudge/credentials.json`）、`PYTRIO_API_KEY`、SwanLab 凭据、或官方测试集 `test.jsonl`。接力运行前请自行配置 `trio login`、`swanlab login`、`rsijudge login --url https://rsi-judge.115.zone`。

---

## 2. 真实战绩与实时榜单对照（截至 `2026-12-25 11:41`）

| 排名 | 队伍 / 版本 | 正式分数 | 说明 |
|---:|---|---:|---|
| 1 | Deepsleep（北京邮电大学） | **37.75** | 4 轮，断层第一 |
| 2 | dedecat（中国科学院大学） | **13.38** | 1 轮 |
| 3 | 113-1（清华大学） | **10.13** | 2 轮 |
| 4 | lql518（清华大学） | **8.25** | 2 轮 |
| — | **官方未微调基座 `Qwen3.5-4B`** | **`5.50`** | **仅 9/27 队超过基座** |
| **预计** | **V10 `r_mk2m82vc3n`（`lean-prover-v10-ultimate`）** | **`~2.8–3.5`（收尾中）** | `788/800` 时已有 **`21` 次 `lean_check proved`**（10 题），`~2.1×` 旧基线 |
| 17 / 27 | **V4 `r_c9wmkwcav4`（`lean-prover-sft-v4-64k`）** | **`1.63`** | `11/800` `lean_check proved`（6 题），`642/800` 非空 |

### 关键模型权重与训练曲线

- **V4 基线权重**：`trio://run_el7v916ggnbg/sampler_weights/lean-prover-sft-v4-64k`
- **V10 终版权重**：`trio://run_09awjhu7waay/sampler_weights/lean-prover-v10-ultimate`（`723/723` 步，`bs=4`, `rank=24`, `lr: 8e-5 -> 1e-5`, `2,891` 条零泄漏数据）
  - 中间检查点：`trio://run_09awjhu7waay/sampler_weights/lean-prover-v10-ultimate-step600`
  - **SwanLab 曲线**：https://swanlab.cn/@xingyuan/rsi-ai4s-2026-lean/runs/nmxwgh24 （`9,529` 条记录已上传）

---

## 3. 全版本迭代脉络（V4 → V10）

完整细节与原始日志见 [prep/POSTMORTEM.md](prep/POSTMORTEM.md) 与 [PREP_PLAN_ZH.md](PREP_PLAN_ZH.md)。

| 版本 | 核心改动 | 关键脚本 | 本地 `val40+train10` 结果 | 结论 |
|---|---|---|---|---|
| **V4** | 首批多轮 SFT（64K） | `prep/build_multiturn_sft_v4.py` | `mean=20.0%`, `train10=0/10`, `val40=25.0%` | 正式分 **`1.63`**（低于未微调基座 `5.50`） |
| **V5** | 128K + 外部数据蒸馏（3×A100） | `prep/tickey_v5_distill_3gpu.sh` | 打通 Lean 4.36 + Mathlib 环境 | 验证 `build_v5_seed_package.py` 流程 |
| **V6** | Native `<think>` + SFT + CISPO | `prep/tickey_v6_sft_cispo_3gpu.sh` | 搭建多卡 SFT+CISPO 闭环 | 发现 `lean_query` 泛滥问题 |
| **V7** | Curriculum + CISPO（冠军基底） | `prep/tickey_v7_curriculum_cispo.sh` | `v7_bridge_sft_step24` 稳健新高 | 形成 `sft_v7_champion` 数据包 |
| **V8** | 零 query 奖励（`0.0` + `-0.03` 惩罚） | `prep/tickey_v8_clean_cispo.sh` | `queries: 161–199 -> 13–28`；产出 `124` 条 golden | 证明 **9/16 过采样会过拟合**（`35% -> 30%`） |
| **V9** | Hard Mathlib 分层挖掘（零泄漏） | `prep/v9_mathlib_distill_pkg/mine_hard_goedel_v9.py` | **`662/1,800 (36.8%)`** REPL 验真通过 + `171` 子目标 | 补齐 `Polynomial`/`ZMod`/`Matrix`/`Nat.Prime`/`Finset` 空白 |
| **V10** | Hard Mathlib SFT + CISPO（4×A100） | `prep/tickey_v9_mathlib_distill.sh` | `Pass@1=36%`, `Any@2=42%`, **`Any@4=46%`**, `queries -67%` | 最终用其零泄漏资产在 PyTRiO 训练 `v10-ultimate` |

---

## 4. 这次没有出高分的 5 个核心教训（必读！）

### 教训 1：PyTRiO 线上只跑了 SFT，没跑 RL，`lean_query` 暴涨 `16×`！
- **铁证**（`trajectories.jsonl` 实测）：
  - 旧基线 `r_c9wmkwcav4`（`800` 条）：`lean_query = 65` 次（**`0.08` 次/题**）
  - V10 `r_mk2m82vc3n`（`735` 条）：`lean_query = 934` 次（**`1.27` 次/题，暴涨 `16×`！**）
- **原因**：在 Tickey A100 上，压制无意义查库靠的是 **CISPO RL 的 `0.0` query 奖励 + `-0.03` 垃圾查库惩罚**；但提交到 PyTRiO 的 `lean-prover-v10-ultimate` **只做了 SFT（没有把 CISPO RL 搬上 PyTRiO）**，导致线上模型把宝贵的 `soft_tool_budget=9` 轮预算浪费在了查库上。

### 教训 2：过度 SFT 损害了 `Qwen3.5-4B` 未微调基座的直觉能力（`1.63/2.8 < 5.50`）
- **铁证**：
  - 官方未微调基座 `Qwen3.5-4B` 得分 **`5.50`**，榜单上 **27 支队伍里只有 9 支超过它**。
  - V10 相比 V4 新解出了 **`7` 道题**（`test_027/039/046/049/072/083` 等），但反而**丢掉了 V4 原本 `3/8` 通过的 `test_029`**。
  - `sft_v6` 外部数据分布严重失衡（`Polynomial=0%`, `ZMod=0%`, `Matrix=0.3%`, `Nat.Prime=0.5%`, `linarith=73.9%`），即便 V9/V10 补了 `662` 条 Hard Mathlib，**2,891 条离策略 SFT 依然会引发部分灾难性遗忘**。

### 教训 3：本地 `val40` 与官方 `test` 存在巨大难度落差
- `sft_v4` 在本地 `val40` 有 `25.0%`，但在官方 `test` 只有 **`1.63%`**；而 `train10`（官方训练集抽样）`sft_v4=0/10`、`V10=1/10`（`train_280`）——**`train10` 才是更接近官方 `test` 难度的温度计！**
- **教训**：后续本地选型必须以 **`official_train`（`n=303`）分层抽样 + 未见困难 Mathlib 题** 为准，绝不能只盯着 `val40`。

### 教训 4：不要盲目在 Tickey 练完才搬到 PyTRiO 做纯 SFT
- 比赛规则要求正式提交的 `model_id` **必须是 PyTRiO checkpoint URI**，Tickey 的 LoRA `.safetensors` 不能直接登记为正式模型。
- Tickey 免费 A100 最适合做 **大规模数据合成/验证 + 配方快速消融**；真正的最终策略优化（尤其是 **on-policy RL**）必须直接跑在 **PyTRiO** 上。

### 教训 5：工程与网络踩坑备忘
- **PyTRiO 代理坑**：Windows 若 `NO_PROXY` 含 `[::1]`，`httpx` 会报 `Invalid port: ':1]'`；运行前先执行：
  ```powershell
  . "D:\vibe math\rsi-ai4s-2026\prep\set_pytrio_env.ps1" -Direct
  ```
- **Clash Verge TUN 劫持坑**：`mode: global` 下 `pytrio.com` 会出现 `SSL: UNEXPECTED_EOF_WHILE_READING`；开跑前务必先跑：
  ```powershell
  curl.exe -sS -o NUL -w "HTTP=%{http_code}\n" -m 8 --noproxy "*" https://pytrio.com/
  ```
- **Cloudflare `HTTP 522` / `unconfirmed.jsonl`**：偶发提交超时会被写入 `outputs/lean_prover/<round_id>/unconfirmed.jsonl`；轮次跑完后务必跑：
  ```powershell
  rsijudge recover outputs\lean_prover\<round_id>
  ```
- **Tickey 拉取小文件技巧**：Windows `res pull` 容易触发 S3 `ECONNRESET`；改用 `tickey ask` 把小文件拷到 `/workspace/<dir>/` 再 `tickey get` 只需几秒。
- **计费中断恢复**：PyTRiO 余额不足报 `409 - billing insufficient balance` 时不会丢进度，充值后**不带 `--new-round`** 重新运行原命令即可续跑。

---

## 5. 给接力队友的下一步行动清单（目标：先破 `5.50`，再冲前 5）

1. **第一优先级（性价比最高）：从原始 `Qwen3.5-4B:peft:256k` 直接跑基线诊断**
   - 在官方训练集 `--mode train`（不占轮次）上测出 **未微调基座 + 当前 `prep/agent_v1/run.py`** 的分数，确认问题是在**权重**还是在 **Agent 提示词/工具循环**（尤其是 `soft_tool_budget=9` 和 `require_proved_before_submit=True`）。
2. **第二优先级：在 PyTRiO 上直接跑 on-policy RL（CISPO/GRPO），禁止继续堆大 SFT**
   - 复用 [prep/pytrio_cispo_rl_train.py](prep/pytrio_cispo_rl_train.py)；
   - 强制加入 V8 验证有效的 **`lean_query` 零奖励 + 滥用惩罚（`-0.03`）**；
   - **以原始基座（或极轻 `<200` 条高质量修复轨迹 SFT）作为 RL 起点**，避免遗忘基座的零样本 Lean 能力。
3. **第三优先级：补充材料合规上传**（每轮 `800/800` 后 24 小时内必须完成）：
   ```powershell
   rsijudge recover outputs\lean_prover\<round_id>
   rsijudge validate outputs\lean_prover\<round_id>\trajectories.jsonl --expected 800
   # 打包 materials.zip = trajectories.jsonl + materials.json + agent/
   rsijudge upload lean_prover <round_id> materials.zip --swanlab <实验链接>
   ```
   参考工具：[prep/pack_and_upload_materials.py](prep/pack_and_upload_materials.py)。

---

## 6. 仓库目录说明

```text
rsi-ai4s-2026/
├── HANDOFF_FOR_TEAMMATE_ZH.md   # 本交接文档（结论、教训、下一步）
├── PREP_PLAN_ZH.md              # 早期备赛规划
├── README.md                    # 仓库总览
└── prep/
    ├── POSTMORTEM.md            # V4–V10 完整复盘日志
    ├── TICKEY_RL_DESIGN_ZH.md   # CISPO/GRPO 与奖励设计
    ├── PYTRIO_SETUP_ZH.md       # PyTRiO 环境配置
    ├── agent_v1/                # 正式评测 Agent（提示词、工具循环）
    ├── pytrio_sft_train.py      # PyTRiO SFT 训练脚本
    ├── pytrio_cispo_rl_train.py # PyTRiO CISPO RL 训练脚本
    ├── pack_and_upload_materials.py # 赛后材料打包与上传辅助
    ├── v5..v9 打包/蒸馏/验证脚本  # 各版本完整可复现代码
    └── v10_ultimate_meta.json   # V10 权重与 SwanLab 元数据
```
