# 免费 Tickey 4×A100 强化学习（Multi-Turn Exact-CISPO）与零成本选优方案

> 目标：**0 元 PyTRiO 试错成本**。把所有 SFT 步数消融、多轮在线强化学习（CISPO RL）、Agent 预算调优与 50+191 题评测选优 **100% 放在免费 Tickey A100-80GB 集群（`c3`）完成**；找到并验证出分数最高的**唯一冠军方案**后，最后只在 PyTRiO 上一次性复刻并提交正式轮次。

---

## 一、核心边界与三大关键事实

1. **为什么不能用 `test.jsonl`（100 道正式考题）在 A100 上挑模型，但可以用本地合法评测集挑？**
   - `handoff/ai4s-kit/data/lean_prover/test.jsonl` 虽然下载到了本地供 SDK 推理交互，但大赛规则严禁对 `test.jsonl` 做任何离线训练、蒸馏、强化学习或针对 `test.jsonl` 调参选模型（复审材料包与脚本，违规直接取消成绩）。
   - **合规平替**：我们使用完全隔离的 **`bench_eval50`（10 道官方 `train.jsonl` 留出真题 + 40 道 `miniF2F-valid`）** 以及完整 `miniF2F-valid`（231 题）在免费 Tickey A100 上做全量多轮评测与选优——**100% 合规、零泄漏、且完全免费**。

2. **为什么最后提交前仍需在 PyTRiO 上跑唯一一次最终训练？**
   - 比赛评测接口（`rsijudge --mode test`）强制要求传入 `trio://run_xxx/sampler_weights/...` 格式的云端权重 ID，且复审核验对应的 PyTRiO 训练记录与 SwanLab 链接；PyTRiO 未开放本地 `.safetensors` 权重直接上传导入接口。
   - **省钱闭环**：不在 PyTRiO 上做任何消融实验或本地 `bench_eval50` 评测！在免费 Tickey 4×A100 上跑完多轮 CISPO 强化学习后，不仅锁死**唯一最优超参**，还会把 **RL 进化后的 `Qwen/Qwen3.5-4B` 自己用原生 `<think>` 多轮修错证出的全部黄金轨迹（On-Policy Self-Play RFT Corpus）** 导出回来。最后在 PyTRiO 上只需花 **~¥10–¥15** 一次性训出最终权重（黄金轨迹 SFT + 6 步极简 CISPO 收尾），直接砍掉 80%+ 远程算力开销。

3. **`Qwen/Qwen3.5-4B` 架构精确适配（已核验 `modeling_qwen3_5.py`）**
   - `Qwen/Qwen3.5-4B` 权重结构为 `Qwen3_5ForConditionalGeneration`（加载后立即释放 `model.visual` 视觉塔，仅占 ~8 GB 显存），文本主干含 **24 层 `Qwen3_5GatedDeltaNet` 线性注意力 + 8 层 `Qwen3_5Attention` 全注意力**（自带纯 PyTorch `torch_chunk_gated_delta_rule` 回退，无需编译脆弱的 C++ CUDA 扩展）。
   - **全覆盖 LoRA Target Modules（`r = 24, alpha = 48`）**：
     - 全注意力层（8 层）：`q_proj`, `k_proj`, `v_proj`, `o_proj`
     - GatedDeltaNet 线性注意力层（24 层，占 3/4 层数，不可漏配！）：`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`
     - MLP 层（32 层）：`gate_proj`, `up_proj`, `down_proj`

---

## 二、Tickey 4×A100 四阶段强化学习与选优流水线

已核验当前 Tickey `c3` 集群空闲 101 张 `A100-SXM4-80GB`，共享池剩余 **5 张 A100** 可用（挂载已验证离线包 `g-u040a622a-mathlib-v4360:1` 免 `lake/git` 直连 Lean 4.36.0 REPL，启动仅需 3.3 秒）。

### Stage 1：原生 `<think>` 保护的多轮工具调用 SFT 步数消融
- **数据**：`train_sft_v6.jsonl`（1,297 条零泄漏 REPL 验证轨迹，其中 **637 条为 2–3 轮编译报错修复 / `sorry` 子目标拆解轨迹**，100% 剥离外部异构 `<think>`，用 `preserve_thinking=True` 仅从 `<tool_call>` 起算 loss）。
- **步数消融与早停门禁**：分别在 `step = 40`、`step = 60`、`step = 80` 保存快照，4 张 A100 并行在 `bench_eval50`（`--max-tokens 12288 --soft-tool-budget 9`，`Pass@1` 与 `Pass@4`）上实测打分，**只保留 `bench_eval50` 分数最高的 SFT 底座**进入 Stage 2 RL。

### Stage 2：On-Policy 多轮工具交互 Exact MiniMax-M1 CISPO 强化学习
复用已验证 `v7.2 A1`（曾在 `miniF2F-test` 取得 `30.84% -> 35.24%` 跃升）的精确 CISPO 内核，升级为**原生多轮函数调用（`lean_check` + `lean_query`）在线 RL**：
1. **零泄漏难题池（共 618 题，0 重叠）**：
   - `official_train` 训练子集 `293` 题（重点攻坚与正式赛题同源的 AIME/组合/代数难题！）+ `miniF2F-valid` 训练子集 `191` 题 + `rl_hard_candidates` 边界题 `134` 题（严格剔除 `bench_eval50` 50 题与全部 `test.jsonl` / `miniF2F-test`）。
2. **4×A100 并行多轮 Rollout（每题采样组大小 $G = 8$，最多 $T = 4$ 轮 REPL 交互）**：
   - 模型自主生成原生 `<think>...</think><tool_call>...</tool_call>`；
   - 本地 16 进程 Linux Direct-REPL 实时返回真实 Lean 4.36.0 编译器报错、剩余 `goals` 或 `lean_query` 引理签名；
   - 完整记录每一轮 assistant 采样 token IDs 与采样期精确 `old_logp`（同一 PyTorch SDPA + Chunk-64 引擎生成与训练，**生成/训练 logprob 误差 `< 1e-3`**）。
3. **层次化可验证奖励函数（Verifier Reward）**：
   - **完整无公理污染证明（`status == "proved"` 且 `#print axioms` 无 `sorryAx`）**：
     $$R = 1.0 + 0.08 \cdot \max\!\left(0,\; 1 - \frac{\text{total\_gen\_tokens}}{10240}\right)$$
     （在保证证出绝对优先的前提下，温和奖励精炼 `<think>` 与少轮次命中，抑制无效啰嗦截断！）
   - **仅当该题 8 条轨迹全未证出（`0/8 proved`）时的破平局语法/子目标引导分**：
     - 合法调用 `lean_check(allow_sorry=True)` 构造出编译无报错的 `have` 子引理骨架并拿到非空 `goals`：$R = 0.08$；
     - 发出合法工具调用但战术报错：$R = 0.01$；
     - 未能闭合 `</think>` 或空工具调用（截断）：$R = -0.10$（直接惩罚并消灭首轮 40.4% 的截断病灶！）。
   - *注：一旦同组内有 $\ge 1$ 条轨迹真正 `proved`，所有未证出轨迹的 $0.08/0.01$ 奖励全部归零，确保二值正确性 100% 主导梯度方向！*
4. **Exact MiniMax-M1 CISPO 损失更新 + 25% SFT Replay + 原子回滚门禁**：
   - 组内标准化优势：$A_i = \frac{R_i - \mu_R}{\sigma_R + 10^{-5}}$（仅在 $\sigma_R > 10^{-5}$ 的有效信息组上更新）；
   - **无下界裁剪、仅上界重要性权重截断**（`eps_high = 0.25`，停止梯度，$\mu = 2$ 个 inner epochs + 分块 `chunk=1024` FP32 `lm_head` 彻底杜绝 80GB OOM）：
     $$\mathcal{L}_{\text{CISPO}} = -\frac{1}{|M|} \sum_{t \in M} \operatorname{sg}\!\left(\min\!\left(\frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)},\; 1 + \epsilon_{\text{high}}\right)\right) A_i \log \pi_\theta(a_t|s_t)$$
   - 每步混入 `25%` 的 Stage-1 多轮修复 SFT batch 防止工具 XML 格式退化；
   - 每完成 1 轮 RL Generation 自动在 `bench_eval50` 上复测：创新高则原子更新 `best_lora`，退化则自动回滚至上一代 `best_lora`。

### Stage 3：导出冠军配方与 On-Policy RL 自博弈黄金轨迹库
- 输出完整对比成绩单 `ablation_scoreboard.json`（`Base` → `SFT 最优步数` → `CISPO RL 最优代`，含 `official_train10` 与 `minif2f_val40` 分项得分及截断率变化）；
- 导出 `rl_onpolicy_golden_trajs.jsonl`（RL 过程中 `Qwen/Qwen3.5-4B` 自己用原生 `<think>` 多轮修错证出的全部新轨迹）；
- **确认在免费 A100 上实测分数大幅跃升后**，再用导出的数据与最优超参在 PyTRiO 上一次性低成本复刻并提交正式轮次。
