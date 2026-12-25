# AI4S 数学赛道（lean_prover）无凭证准备方案

> 基于 2026-12-19 对 `D:\agnes-rsi-report` 旧实验、平台公开资料和本机环境的检查。  
> **2026-12-20 更新：报名审批通过；队伍令牌已生成并保存到 `~/.rsijudge/credentials.json`；官方数据已下载（`VERSION` 1.1.1，train 303 / test 100）；`rsijudge prepare lean_prover` 正在重试（第一次因 Lean 4.36.0 工具链下载中断失败）。**

## 0. 一句话结论

没有队伍令牌时，**已经可以完成三件高价值的事**：

1. 准备 **Lean 4.36.0 + Mathlib v4.36.0 + REPL** 的评测环境（`rsijudge prepare` 不需要平台登录）；
2. 把旧实验的 **Goedel / miniF2F** 数据转成比赛格式，搭本地训练集、验证集和工具调用评测；
3. 用 8 张 A100 做 Qwen3.5-4B 的基线、SFT/RL 预实验、合成数据与本地评测——但**正式提交的权重仍要按比赛规则用 PyTRiO 训练**（除非确认 PyTRiO 支持导入本地权重）。

官方数据包现已下载：`train.jsonl` 303 题、`test.jsonl` 100 题、Lean 工作区模板、`VERSION` 1.1.1。**测试题不得以任何形式用于训练、合成或蒸馏。**

## 1. 已开始的工作

- 已在本机后台运行：

  ```powershell
  cd "D:\vibe math\rsi-ai4s-2026\handoff\ai4s-kit"
  D:\miniconda3\python.exe -m rsijudge prepare lean_prover
  ```

  日志：[prepare.log](</D:/vibe math/rsi-ai4s-2026/prep-logs/prepare.log>)

- 已验证：官方 SDK `Env("lean_prover", mode="train", data_dir="...prep/data/minif2f_test")` 能初始化并加载 226 条本地代理题，工具为 `lean_check / lean_query / submit`，版本 `sdk 0.1.4 / topic 0.2.2 / data local-proxy`。
- 2026-12-20 队伍令牌已生成并保存到 `~/.rsijudge/credentials.json`；官方数据已下载（train 303 / test 100，`VERSION` 1.1.1）。
- Tickey `rsi-lean436-prep-v3`（job `2134522924810371072`）已 succeeded：Lean 4.36.0 + Mathlib v4.36.0 环境 smoke test **PASSED**；但 Goedel 全量验证在脚本 `bad escape \l` 处崩溃，产出 0 条 verified，需要修复验证脚本后重跑。该结果的详细日志在 `prep-logs/tickey_prep_v3.log`。
- 本机是 **RTX 5070 Ti Laptop 12 GB**，不是 A100；当前 `nvidia-smi` 只看到这一张卡。
- 到 23:02 为止，Lean 4.36.0 工具链（616 MB）已下载约 70 MB；本机到 `releases.lean-lang.org` 约 **0.1–0.2 MB/s**。按此速度，工具链约 1 小时，后续 Mathlib 预编译缓存约 5 GB 会更久。**建议改到 A100 节点或有更好网络的机器上 prepare**。
- Tickey 只读检查结果：
  - `c2`：A100-SXM4-80GB，空闲 23 / 已用 136 / 总 159；
  - `c3`：空闲 96 / 已用 48 / 总 144；
  - `Friends' shared A100 cap: 6 of 8 in use, 2 left for new jobs`；
  - 没有显示 “Your own A100s”。现有 exp14 作业仍在排队/运行。**8 张 A100 具体指哪套资源，需要你确认。**

## 2. agnes-rsi 里可直接复用的资产

### 2.1 数据（已在本机）

| 文件 | 内容 | 用途 |
| --- | --- | --- |
| `D:\agnes-rsi-report\lean-harness\data\goedel-workbook-proofs.parquet` | 29,750 条 Goedel Lean Workbook 证明 | 训练语料 |
| `D:\agnes-rsi-report\lean-harness\data\sft_goedel.jsonl` | 29,723 条 `{prompt, statement, proof}` | SFT 语料 |
| `D:\agnes-rsi-report\lean-harness\audit_results\minif2f_test.jsonl` | miniF2F Lean4 test 244 条（去注释后 226 条可用） | 固定验证集 |
| `D:\agnes-rsi-report\lean-harness\audit_results\minif2f_valid.jsonl` | miniF2F Lean4 valid 244 条（去注释后 231 条） | 选参/门控 |
| `D:\沈腾算法\data\lean\minif2f-lean4-test.jsonl` | 同一 miniF2F test 原始数据 | 对照 |

已做泄漏检查：Goedel 与 miniF2F **test 有 4 条**（2 道题各 2 份证明）重叠，与 valid 有 1 条重叠。本地代理数据已剔除这 5 条，记录在 `prep/data/goedel_sft/removed_minif2f_overlaps.json`。

### 2.2 已经复现出的基线/配方

| 实验 | 数据/配方 | miniF2F test | 结论 |
| --- | --- | ---: | --- |
| Qwen2.5-1.5B 零样本 | 无 | 0 / 226 | 基座完全不会 |
| Qwen2.5-1.5B + LoRA SFT | Goedel 20k / 700 步 | **9.73%**（22/226） | 可用基线 |
| Qwen2.5-1.5B + LoRA SFT | Goedel 29k / 1400 步 | 2.21%（5/226） | **过拟合，禁止照搬这个步数** |
| Qwen2.5-Math-7B RSI v3 | 纯 Lean、课程、Pass@6、2 轮报错修复、Online DPO | Pass@1 21.24% / Repaired 29.20% | 历史最佳 7B 配方之一 |
| Qwen3-14B v4 | RAG + GRPO + Harness | Pass@1 18.58% / 29.20% | 14B 对照 |
| 双模型 v5 | 14B Planner + 1.5B Jev | 总通过 33.63% | 比赛推理禁止多模型/子 Agent，不能直接搬 |
| **v7.2 A1（最强单模型）** | Goedel-SFT 7B + LoRA r=24 + 精确 CISPO（μ=2，无 harness，无 MoL） | **Pass@1 30.84%、Pass@2 35.24%（N=227）** | **最值得移植到 Qwen3.5-4B 的配方** |
| v7.2 A2/A3 | Prefill-MoL / 双模型联合 | 17.18% / 17.18% | 不如 A1；且多模型不合规 |
| v8 循环预填充等 | 机制研究 | 多轮回滚，未稳定超过基线 | 暂不作为主线 |

关键源文件：

- [qwen7b_lean_rsi_v3.sh](</D:/agnes-rsi-report/lean-harness/qwen7b_lean_rsi_v3.sh>)：7B SFT + 2 轮修复 + Online DPO；
- [lean_v72_mol_rsi.sh](</D:/agnes-rsi-report/lean-harness/lean_v72_mol_rsi.sh>)：v7.2 A1/CISPO 完整实现（注意其中含 `Prefill-MoL` 分支，A1 是 `MODE=s1a_nomol`）；
- [RESULT.md](</D:/agnes-rsi-report/lean-harness/RESULT.md>)：1.5B SFT 基线与踩坑；
- [PAPER_EXPERIMENTS.md](</D:/agnes-rsi-report/PAPER_EXPERIMENTS.md>)：全部锁定盲测结果；
- [verify_proofs.py](</D:/agnes-rsi-report/lean-harness/verify_proofs.py>)、[verify_goedel.py](</D:/agnes-rsi-report/lean-harness/verify_goedel.py>)：Lean 判分；
- [V9_TRAINING_PLAN_ZH.md](</D:/agnes-rsi-report/lean-harness/runs/v9_train_plan/V9_TRAINING_PLAN_ZH.md>)：最新数据清洗、去重、预算实验设计。

### 2.3 可复用的经验（按重要性）

1. **数据质量 > 堆步数**：29k/1400 步比 20k/700 步更低的 loss，但 miniF2F 从 9.73% 跌到 2.21%。必须有独立验证集和早停/回滚。
2. **用验证过的 Goedel 证明**：未验证的 Lean Workbook 候选只会让模型学语法，SFT 后仍接近 0%。
3. **单条证明单进程验证**：批量编译时一条失败会污染后续/丢失公理检查；必须检查 `sorry/admit`、`#print axioms`、退出码。
4. **过滤注释废题**：miniF2F 有 17/18 条题被注释掉，文件可能没有定理，直接 `lean` 会 exit 0 被误判通过。
5. **版本对齐**：旧实验本地 Lean 4.35.0-rc2 / mathlib-v4350 与作业内版本不一致，出现过 9.73% vs 0/226 的假结果。现在统一用 SDK 的 **Lean 4.36.0 + Mathlib v4.36.0**。
6. **多轮修复有效**：7B 的 Pass@1 21.24% 在 2 轮编译错误修复后到 29.20%。比赛的 `lean_check` 工具正好提供该信号，应在 Agent 提示词/训练轨迹中利用。
7. **推理期限制**：比赛只允许 Qwen3.5-4B 单模型、单条轨迹；旧实验的 Pass@6 投票、Planner+Jev 双模型、RAG 证明库、外部 Critic 都不能直接用于正式评测。RAG 证明记忆还可能被认定为“内置证明库”，不要搬。
8. **v7.2 A1 的经验**：LoRA r=24 + 精确 CISPO（无下界 clip、仅上界 `eps_high=0.25`、有效 token 归一、每次 rollout μ=2 epoch、不回滚 LoRA EMA、30%-50% replay）明显强于只做 SFT。该配方可移植到 PyTRiO 训练 API。
9. **平台工程经验（Tickey 旧作业）**：容器可写层 50 GiB、`/dev/shm` 大；大权重放 `HF_HOME=/dev/shm`；下载用 HF + mirror 双源重试；钉死 transformers 版本防 vLLM 冲突；避免把大 bundle 打印到会话；长任务必须断点续跑。这些用于本地 A100 实验，不要带到 PyTRiO 的容器假设里。

## 3. 比赛和旧实验最大的三点不同

1. **基座变了**：旧最强 A1 是从 `Goedel-Prover-SFT 7B` 起步，本身已会 Lean；比赛必须从 `Qwen3.5-4B`（通用/多模态后训练模型）起步。旧 v7.2 A1 的 30.84% 是参考上界，不是 Qwen3.5-4B 的保证。
2. **交互协议变了**：旧实验是“生成完整证明文本 → 编译器判分”；比赛是 **OpenAI function calling**：模型要主动调 `lean_check(proof)`、`lean_query(code)`、`submit(proof)`，最多 30 次。只做原始证明补全的 SFT 不够，需要 **tool-call 轨迹 SFT**（系统提示 + 题面 + 定理陈述 + tool call + tool result + submit）。
3. **推理约束更严**：一次作答只有一条轨迹，不能同题多次采样后投票；每题 8 次独立作答；上下文 128K；自定义工具不能调用模型/子 Agent；不得内置证明库。旧实验的 Pass@6、双模型、RAG 记忆、Critic 排序都要丢弃或蒸馏进单个模型。

## 4. 无凭证当前可执行清单

### P0（现在，不需要令牌/A100）

- [x] 下载并校验官方公开资料包，整理交接包（已完成）。
- [x] 用 `rsijudge` 的 `lean_prover` 插件验证本地代理数据 schema（226 / 231 / 29,632 条）。
- [ ] 完成 Lean 4.36.0 + Mathlib 4.36.0 + REPL 的 `prepare`（本机慢，建议改 A100 节点）。
- [ ] 用官方 SDK `Env("lean_prover", mode="train")` + 官方 `agents/lean_prover/run.py` 跑通 2-5 题的本地工具循环（可先用 scripted mock 模型验证 30 次预算、submit、轨迹格式）。
- [ ] 写 tool-call SFT 轨迹构造器：对 Goedel/miniF2F 的 reference proof 生成 `lean_check` → `submit` 轨迹；对失败/修复样本生成多轮轨迹。

### P1（有 A100 / PyTRiO 账号即可，不需要队伍令牌）

- [ ] 下载/挂载 `Qwen/Qwen3.5-4B`（HF 公开、非 gated，约 4B；当前已确认可访问）。
- [ ] 零样本基线：官方 base agent 在 miniF2F 226 题上跑 `--mode train --attempts 8`，记录工具调用率/通过率/上下文长度。
- [ ] Goedel 20k/700 步 LoRA SFT 复现（Qwen3.5-4B），在 miniF2F valid/test 上评估；**先 700 步，不要直接 1400 步**。
- [ ] 工具调用 SFT：将 reference proof 变成 function-call 轨迹；对比“只用 SFT proof 文本”和“tool-call SFT”。
- [ ] 用 v7.2 A1 的 CISPO 配方做小规模 RL 预实验（奖励 = Lean 验证通过），看是否能把 miniF2F pass@1 继续抬高。
- [ ] 合成数据：用本地 A100 上的大模型或 Qwen3.5-4B 自身生成更多证明/修复轨迹，全部用 Lean 4.36.0 验证后入库；**不得使用任何测试题**。
- [ ] 记录 SwanLab；所有训练配置、数据哈希、验证脚本版本对齐。

### P2（拿到队伍令牌后）

- [ ] `rsijudge login` + `rsijudge download lean_prover`。
- [ ] 只把 `train.jsonl`（303 题）用于训练；`test.jsonl` 严格隔离，禁止以任何形式进入训练/合成/蒸馏。
- [ ] 用 `train.jsonl` 的 reference proof 生成 tool-call SFT/RL 数据；留出 20-30 题做本地验证（或只用 miniF2F 验证）。
- [ ] 正式训练在 **PyTRiO** 上完成，得到可写入 `model_id` 的权重路径。
- [ ] 正式评测前检查：SDK/插件/数据版本、model_id、采样参数、30 次工具预算、128K 上下文、800 条轨迹、24 小时内上传 `materials.zip`。
- [ ] 拿到 test 后只做格式/预算检查，不针对 test 调参。

## 5. 需要你确认的事

1. **8 张 A100 在哪里**？当前本机只有 RTX 5070 Ti；Tickey 只看到共享池上限 8 张（当前已用 6、剩 2），没有显示自有 A100。是 Tickey、另一台服务器（需要 SSH/命令），还是 PyTRiO 的资源？
2. 是否允许我用这些 A100 提交/排队作业？现有 exp14 作业能否暂停/让出卡？预算上限多少？
3. PyTRiO 账号是否已注册（目前本机无 `~/.pytrio`，`PYTRIO_API_KEY` 未设置）？如果没有，建议现在注册，审批前即可拿 API Key；100 元代金券要等队伍审批通过。
4. 本机的 `rsijudge prepare` 很慢，是否继续让它跑，还是改到 A100 节点重新 prepare？

## 6. 本次生成的本地文件

- [prep/README.md](</D:/vibe math/rsi-ai4s-2026/prep/README.md>)：本地代理数据与官方 SDK 的用法；
- [prep/convert_datasets.py](</D:/vibe math/rsi-ai4s-2026/prep/convert_datasets.py>)：把 Goedel / miniF2F 转成比赛 schema，剔除与 miniF2F 的 5 条重叠；
- `prep/data/minif2f_test/`（226 条）、`prep/data/minif2f_valid/`（231 条）、`prep/data/goedel_sft/`（29,632 条）；
- [prep/audit_overlap.py](</D:/vibe math/rsi-ai4s-2026/prep/audit_overlap.py>)：泄漏检查；
- [prep-logs/prepare.log](</D:/vibe math/rsi-ai4s-2026/prep-logs/prepare.log>)：prepare 日志；
- [tickey-resources.json](</D:/vibe math/rsi-ai4s-2026/tickey-resources.json>)：只读资源列表（不含密钥）。
