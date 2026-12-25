# POSTMORTEM — `rsi-ai4s-2026` Tickey `lean_prover` 准备作业（v1–v4）

> 按 `D:\agnes-rsi-report\GEMINI.md` 铁律 2 落盘。未完成根因确认与 `tickey ask` 审查 PASS 前，**禁止再次提交 Tickey GPU 作业**。

## 1. 作业账本

| 版本 | Job ID | 集群 | 最终状态 | 费用 | 关键结果 |
| --- | --- | --- | --- | ---: | --- |
| v1 | `2134310264688869376` | `c3` | `succeeded` | 3.04 CNY | Aliyun `pip` 下载 `transformers-4.57.1` 超时（1.6/12 MB）；容器无 `curl`；`\| tail` 掩盖退出码 |
| v2 | `2134493762552856576` | `c3` | `succeeded` | 2.85 CNY | 离线 wheelhouse 8s 装完；`elan` 4s + Lean `v4.36.0` 29s 装完；`lake update` 因缺 `curl` 失败；parquet 列为 `['problem_id','full_proof']` 无 `formal_statement`；`transformers==4.57.1` 不识别 `qwen3_5` |
| v3 | `2134522924810371072` | `c3` | `succeeded` | 5.23 CNY | `curl`/`git`/`elan`/Lean 4.36.0/Mathlib v4.36.0 缓存 + smoke test **全 PASS**；`Qwen3.5-4B` + `transformers 5.27.1` 加载 **PASS**；Goedel 静态过滤 26,531/29,750；`verify_one` 抛 `re.error: bad escape \l` |
| v4 | `2134571549154353152` | `c3` | `canceled` | 33.14 CNY | **连续运行 2 小时：`[verify 20500/26531] ok=0 rej=20500 rate=0.000`**，人工发现后 `stop` 止损 |

累计已支出：**44.26 CNY**。

## 2. v4 真实返回 vs 预期差异与未闭环根因

- **我方预期**：修复 `re.sub` 的 `lambda _m:` 转义后，`lake env lean --memory=6144 --stdin` 会逐条编译 Goedel 26,531 条证明并输出合理通过率。
- **平台真实返回**：20,500 条全部 `rej`（`ok=0`），耗时 7,528.6s（平均 2.72 条/s，8 并发 ≈ 每条 ~2.9s，明显快于正常 Mathlib 编译耗时）。
- **已确认的工程缺陷**：
  1. `smoke test` 调用的是 `lake env lean --stdin`（**无 `--memory=6144`**），而 `verify_one` 调用的是 `["lake", "env", "lean", "--memory=6144", "--stdin"]` —— 两者命令不一致，未用真实 `verify_one` 跑通哪怕 1 条 Goedel 样本。
  2. `verify_goedel.py` 进度日志未打印前 5 条失败 `reason`，也无“前 50 条 `ok==0` 立即熔断退出”的护栏，导致失败无法从实时日志定位。
  3. **未遵守新铁律**：① 未在提交后立即 `schedule(DurationSeconds=1200)` 设置 20 分钟自动巡检；② 未在提交前走 `tickey ask` 审查并落盘 `.agents/tickey_reviews/<sha256>.pass`；③ 脚本末尾未写 `results/exit_codes.json` 并统一 `exit 0`。
- **尚未确认的唯一根因**（必须通过 20 条样本明文诊断实测验证，禁止盲猜）：
  - 嫌疑 A：Lean 4.36.0 CLI 不接受 `--memory=6144` 参数或与 `lake env lean` 组合报错；
  - 嫌疑 B：`split_full_proof` 拼接出的源码格式/命名空间在 Mathlib v4.36.0 下全部报错；
  - 嫌疑 C：`#print axioms` 或 `ALLOW_AXIOMS` 检查误杀。

## 3. 下一版（v5）提交前硬门禁清单

1. 用完全相同的 `verify_one` 命令先跑 **20 条真实 Goedel 样本**，将每条 `ok / reason / stdout_tail` 明文打印到日志；
2. 启用硬熔断：前 50 条若 `ok == 0`，打印 Top-10 错误原因并立即停止验证循环（但**不 `exit 1`**，把诊断写入 `results/exit_codes.json` 后 `exit 0` 保证 `__tkx` 完整导出）；
3. 静态审计全过：纯 `LF`、`< 55 KB`、`bash -n`、内嵌 Python AST、`set +e; set +o pipefail`、退出前 `kill` 并 `wait` 心跳进程；
4. 先提交 `tickey ask` 审查并拿到明确 PASS；
5. 提交后**立刻**调用 `schedule(DurationSeconds=1200)` 设置 20 分钟自动巡检。


---

## 4. 2026-12-21 PyTRiO `lean-prover-sft-v2` 空 `<think>` 梯度污染复盘

- **现象（平台真实返回 vs 预期）**：
  - 预期：`lean-prover-sft-v2`（302 步，`lr=1e-4`）在正式轮次 `r_c1vfaz3fg8` 上应正常展开数学思考并达到 ~5%+ 证出率。
  - 实测：运行至 `65/800` 条轨迹时巡检发现 `repl_proved_attempts = 0/65`，且模型 `reasoning_content` 长度中位数仅 `206` 字符（约 50 tokens），立即在 `65/800` 处暂停本地进程止损。
- **唯一根因（分词级实证）**：
  - `build_direct_trajectory` 构造的 SFT 轨迹中 `assistant` 消息不含 `reasoning_content`；
  - `Qwen/Qwen3.5-4B` 的 `apply_chat_template(add_generation_prompt=True)` 以 `<|im_start|>assistant\n<think>\n` 结尾，而 `add_generation_prompt=False` 紧接着生成的第 0 个目标 token 即为 `id=248069 ('</think>')`、`id=271 ('\n\n')`；
  - 旧版 `build_assistant_masked_datum` 将这两个 token 的 loss `weight` 设为 `1.0`，连续 302 步高学习率训练强迫模型学会“一进 `<think>` 立即输出 `</think>` 跳过思考”。
- **修复与独立证据要求**：
  - 已在 `pytrio_sft_train.py` 中实现 `preserve_thinking=True`，将空思考块的 `</think>\n\n` 前缀权重严格置 `0.0`（分词单元测试确认首个非零权重 token 为 `<tool_call>`），并以温和参数（`Qwen/Qwen3.5-4B` 64K，`lr=5e-5`，`bs=16 × 36 步`）训练出 `trio://run_y1twc6cnlmx9/sampler_weights/lean-prover-sft-v3-64k`（SwanLab: `i249gmwe`）。
  - **门禁**：必须在本地 `bench_train10` 上拿到实测 `proved > 0` 与正常 `<think>` 长度的闭环证据后，方可动用今日第 2 轮正式评测配额（`--new-round`）。


---

## 5. Tickey 3×A100 蒸馏作业 `rsi-v5-distill-3gpu` (`979bea08c283`) 48 KiB 创建请求体超限复盘（2026-12-21 22:21）

- **我方输入预期**：`tickey_v5_distill_3gpu.sh` 为 `34,243 bytes`，低于本地门禁 `tickey_submit_gate.py` 的 `34 KB (34,816 bytes)` 阈值，预期可通过平台 `48 KiB (49,152 bytes)` 创建请求上限。
- **平台真实返回**：作业在 `stage: preparing`（未调度上卡，`cost_status: unbilled`，0 扣费）立即返回失败：
  `managed provider request is 49404 bytes, exceeding the 49152-byte (48 KiB) budget: the budget bounds the complete training job creation request, including image reference, command and args, hyperparameters, dataset mount references, and environment variables; dataset and model payloads are transported via file storage and are not counted.`
- **唯一根因**：`34,243 bytes` 经 Tickey CLI base64 编码后为 `45,660 bytes`，叠加 `--export results` 注入的 `__tkx` 包装函数（约 `1,150 bytes`）以及 3 个 `--model` 资源挂载项、`--output-model`、`--note` 与默认环境变量 JSON（约 `2,594 bytes`），总请求体达到 `49,404 bytes`，比 `49,152 bytes` 超出 **`252 bytes`**。
- **根治方案与独立验证门禁**：
  1. 按平台官方提示，将内嵌 Python 模块（`dl_model.py`、`distill_worker.py`、`merge_trajs.py`）迁入已挂载的文件存储资源包 `g-u040a622a-rsi-v5-seeds:2`（`v5_seed_pkg` 经对象存储挂载到 `/trisol/input/models/model-2`，**0 字节计入创建请求体**）。
  2. 主脚本 `tickey_v5_distill_3gpu.sh` 精简至 **`< 9 KB`**（加上 base64 + `__tkx` + 全部挂载元数据总请求体 `< 17 KB << 49,152 bytes`，预留 `> 32 KB` 安全余量），并在提交前增加 `est_provider_request_bytes = ceil(len(raw)/3)*4 + 4200 < 45000` 的精确字节预算断言。
  3. 将精简后的 `tickey_v5_distill_3gpu.sh` 连同 `v5_seed_pkg` 内全部 Python 文件一并附带 `-f` 重新通过 `tickey ask` 静态审查并写入新 `.pass` 凭证后再行提交。


---

## 6. Tickey 3×A100 蒸馏作业 `rsi-v5-distill-3gpu-v2` (`dbe59c52351f`) Phase-1 REPL 预检熔断与停手排查记录（2026-12-21 22:36）

- **我方输入预期**：挂载 `g-u040a622a-mathlib-v4360:1` 解压 `ws436_linux_full.tar.zst` 至 `/tmp/pack_lean436` 后，调用 `[$LAKE_BIN, "env", $REPL_BIN]` 启动常驻 Lean 4.36.0 REPL 并通过 Phase-1 三例预检。
- **平台真实返回**：
  - 48 KiB 请求体修复、资源挂载、`ws436_linux_full.tar.zst` 17 秒离线解压、离线 `wheelhouse` 安装（`vllm=0.10.1.1, tf=4.57.1, gpus=3`）全部一次成功（`apt_rc=0, lean_unpack_rc=0, pip_rc=0, vllm_check_rc=0`）；
  - 在 `elapsed=57s` 进入 Phase-1 熔断门禁 `preflight_repl.py` 时，`ExactRepl.start()` 立即（`< 1s`）抛出 `RuntimeError: Lean REPL failed to start: ReplDied`，因 `ExactRepl.start()` 沿用了上游 `stderr=subprocess.DEVNULL`，子进程退出的具体 `stderr` 报错行未打印；脚本按设计在 `58s` 安全熔断、`exit 0` 完整导出 `exit_codes.json`，避免了空跑浪费卡时。
- **严格执行 GEMINI.md 铁律 2（两次失败立即停手禁止盲猜）**：
  1. **立即停手，禁止盲交第 3 次 GPU 作业**。
  2. 先修改 `exact_repl_verifier.py` 将 `stderr=subprocess.DEVNULL` 改为捕获并输出完整 `returncode + stderr`。
  3. 使用零 GPU 消耗的 **Tickey CPU 沙箱**加载同一份 `g-u040a622a-mathlib-v4360:1`（`ws436_linux_full.tar.zst`）与 `g-u040a622a-rsi-v5-seeds:2`，抓取 `lake env repl` 真实 `stderr` 唯一根因（如容器缺 `git`/动态库路径/`LEAN_PATH` 直连），在 CPU 沙箱内实测跑通 `preflight_repl.py` 输出 `PHASE1_REPL_PREFLIGHT_PASS` 并拿到独立闭环证据后，再经 `tickey ask` 静态审查提交 GPU。

- **零 GPU CPU 沙箱实证结论（`331f6f26`，2026-12-21 23:15）**：
  - **唯一根因确认**：`runtime-pytorch-2.7.1-cu128` 镜像未预装 `git`，而 `lake env` 启动时会执行外部 `git`，无 `git` 时 `<1s` 返回码 `1` 退出，真实 `stderr` 原文为：`could not execute external process 'git' / error: external command 'git' exited with code 255`。`repl` 二进制本身与 `glibc` 动态库（最高仅需 `GLIBC_2.17`）完全正常。
  - **免 `lake/elan/git` 直连方案 Linux 实测闭环通过**：在移除 `/usr/bin/git` 的纯净 Linux 环境中，拼齐 `LEAN_PATH`（各 package `.lake/build/lib/lean`）、`LEAN_SYSROOT=$TOOLCHAIN`、`LD_LIBRARY_PATH=$TOOLCHAIN/lib/lean` 后直接执行 `[REPL_BIN]`，实测输出 **`PHASE1_REPL_PREFLIGHT_PASS in 3.5s!`**（首例含加载 Mathlib `3.50s`，后续单次检查仅 `0.01s`）。
  - **升级实施**：`exact_repl_verifier.py` 改为在 Linux 直接使用免 `lake/git` 直连模式（并保留 `stderr=subprocess.PIPE` 完整诊断），趁共享池空出 6 张卡升级为单批合并 **4×A100**（`W0..W3`）提交。


---

## 7. Tickey 4×A100 蒸馏作业 `rsi-v5-distill-4gpu-v3` (`f377e1ba928e`) `vLLM` Triton 缺少 `gcc` C 编译器复盘（2026-12-22 00:04）

- **我方输入预期**：`runtime-pytorch-2.7.1-cu128` 镜像在离线安装 `vllm==0.10.1.1` 后可直接初始化 `vllm.LLM(...)` V1 引擎。
- **平台真实返回**（拉取 `g-u040a622a-rsi-v5-trajs:2` 中 `results/w0.log` 第 39–75 行原文）：
  - 前 5 步（4×A100 挂载、离线 Lean 4.36.0 解包、离线 `vllm==0.10.1.1 + transformers==4.57.1` 安装、免 `git` 直连 REPL 三例预检 **`PHASE1_REPL_PREFLIGHT_PASS in 3.29s!`**、`Goedel-Prover-V2-8B` 16.38 GB 下载）全部一次成功；
  - 第 6 步启动 `vLLM` V1 `EngineCore_0` 导入 `vllm.v1.worker.gpu_worker -> ssd_bmm -> @triton.autotune -> CudaUtils()` 时，Triton JIT 编译 `driver.c` 抛出：
    `File "/opt/conda/lib/python3.11/site-packages/triton/runtime/build.py", line 18, in _build: RuntimeError: Failed to find C compiler. Please specify via CC environment variable.`
- **唯一根因**：`runtime-pytorch-2.7.1-cu128` 为精简 runtime 镜像（非 devel 镜像），未预装 `gcc`/`g++`，而脚本第 2 步仅在缺少 `zstd` 时才运行 `apt-get`（因镜像已有 `zstd`，跳过了 `apt-get` 且未装 `gcc/g++`）。
- **根治方案与独立预检门禁（`v5.4`）**：
  1. 在第 2 步显式检查并安装 `gcc g++ libc6-dev zstd`（导出 `CC=gcc CXX=g++`）。
  2. 在第 3 步（下载 16 GB 模型之前！）直接以 `TRITON_CACHE_DIR=$WORK_DIR/triton_seed` 预编译并实测断言 `from triton.backends.nvidia.driver import CudaUtils; CudaUtils(); import vllm.v1.worker.gpu_worker`，确保 `cuda_utils.so` 编译与 `gpu_worker` 导入 100% 通过。
  3. 第 6 步为 4 个并行 GPU Worker 各自复制独立的 `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `VLLM_CACHE_DIR`，彻底消除 4 进程并发 JIT 写同一缓存目录的竞态，并在任何 Worker 非零退出时自动向主日志打印末尾 30 行报错栈。


---

## 8. Tickey 3×A100 蒸馏作业 `rsi-v5-distill-3gpu-v4` (`9af46edd5f9a`) `TQDM_DISABLE=1` 触发 `vllm 0.10.1.1` `ZeroDivisionError` 复盘（2026-12-22 00:23）

- **我方输入预期**：在顶层脚本设置 `export TQDM_DISABLE=1` 抑制进度条刷屏后，3 个 GPU Worker（`W0`、`W1`、`W2`）均正常初始化 `vLLM` + `4-REPL` 池并调用 `llm.generate(...)` 产出轨迹。
- **平台真实返回**（`9af46edd5f9a` / `2135045550746120192` 日志第 75–125 行原文）：
  - 前 5 步及全部 3 个 GPU Worker 的 `vLLM` CUDA Graph 捕获与 `4-REPL` 池启动**全部一次成功**（`[W0 +403s] vLLM + 4-REPL pool ready!`、`[W1 +411s] vLLM + 4-REPL pool ready!`、`[W2 +417s] vLLM + 4-REPL pool ready!`，`W2` 已完成前 46 次 `lean_check` 构造引导修复样本）；
  - 当 3 个 Worker 首次调用 `llm.generate(prompts, sp)`（未传 `use_tqdm=False`，默认 `use_tqdm=True`）时，在生成完成的统计行统一抛出：
    `File "/opt/conda/lib/python3.11/site-packages/vllm/entrypoints/llm.py", line 1725, in _run_engine: in_spd = total_in_toks / pbar.format_dict["elapsed"] -> ZeroDivisionError: division by zero`；
  - 作业在 `589s` 安全退出并完整导出日志（未浪费 5.5h 空跑）。
- **唯一根因**：
  - `vllm==0.10.1.1` 的 `LLM._run_engine(use_tqdm=True)` 在循环结束后读取 `tqdm` 实例的 `pbar.format_dict["elapsed"]` 做吞吐率除法；
  - 当环境变量设置了 **`TQDM_DISABLE=1`** 时，`tqdm(disable=True)` 不会更新时间字典，`pbar.format_dict["elapsed"]` 恒为 `0`，导致 `total_in_toks / 0` 必抛 `ZeroDivisionError`！而传 `use_tqdm=False` 时，`vllm` 直接跳过整个 `if use_tqdm:` 统计块。
- **双重根治方案与独立预检门禁（`v5.5`）**：
  1. 在 `tickey_v5_distill_3gpu.sh` 中**移除 `export TQDM_DISABLE=1`**（仅保留 `HF_HUB_DISABLE_PROGRESS_BARS=1`）；
  2. 在 `distill_worker.py` 的全部 3 处 `llm.generate(...)` 调用（L265 引导修复、L314 首轮盲证、L379 多轮报错修复）**全部显式传入 `use_tqdm=False`**，并在进入长循环前先用 1 条最小 prompt 执行 `llm.generate(["hi"], SamplingParams(max_tokens=2), use_tqdm=False)` 冒烟断言，确保端到端推理闭环 100% 零异常；
  3. 同时将更新后的 `distill_worker.py` 重新打包上传至 `g-u040a622a-rsi-v5-seeds:4`，附带完整脚本与 `distill_worker.py` 重新通过 `tickey ask` 审查拿 `.pass` 凭证，提交后立即挂 20 分钟自动巡检。

## 9. 本地正式轮次 `r_c9wmkwcav4` `00:14` `APIConnectionError` 根因记录（2026-12-22 00:19）

- **现象**：`r_c9wmkwcav4` 顺利提交 `436 / 800` 后，自 `00:14` 起出现 `42` 次 `APIConnectionError('Connection error.')`（未提交的失败尝试不计入平台已提交作答）。
- **唯一根因**：`clash-verge.yaml` 运行时模式被重置回 `mode: global`（覆盖了 `config.yaml` 的 `mode: rule`），导致 `pytrio.com` 流量绕过 `DIRECT` 规则走了代理节点并在 TLS 握手时触发 `schannel: failed to receive handshake`。
- **修复与验证**：已在 `run_official_test_v4_resume.ps1` 启动前自动运行 `clash_edit_rules.py` + `clash_reload.py` 强制锁定 `mode: rule` + `pytrio.com / rsi-judge.115.zone -> DIRECT`，`curl -I https://pytrio.com/` 与在线采样探针均恢复 HTTP 200，不带 `--new-round` 安全续跑剩余 `364 / 800` 次作答。

## 10. 跨家族教师 `<think>` 蒸馏污染与 `preserve_thinking=True` 归因复盘（2026-12-22 10:25）

- **对照实验现象（50 题冻结基准 `bench_eval50`）**：
  - 将 `Goedel-Prover-V2-8B` 的英文长 `<think>` 原文（含超长截断 `...`）直接写入 `reasoning_content` 训练的 `v5`（`sft-v5` + `cispo-v5`）在 `bench_eval50` 上仅得 `6.0%`（REPL 通过 `4/50 = 8.0%`），而使用空 `reasoning_content` + `preserve_thinking=True` 零掩码的 `sft-v4` 得 **`20.0%`**（`minif2f_val40` 上 `25.0%`）。
- **唯一根因（轨迹逐轮诊断）**：
  - `v5` 平均每题出现 **`2.28` 次空/截断回复**（`tool_calls=None`，`(no output)` / `(output truncated)`），较 `sft-v4` 的 **`0.16` 次/题**激增 **14.2 倍**！
  - 原因在于异构教师模型的英文散文式 `<think>`（尤其带中间截断符 `...`）破坏了 `Qwen3.5-4B` 原生的 `</think>\n\n<tool_call>` 闭合停止分布，导致模型在推理时陷入无限英文独白直至耗尽 token 而不发出 `<tool_call>`。
- **修复与验证（`sft_mix_v6`）**：
  - 编写 `build_sft_v6_native_think.py`，将 3×A100 蒸馏产出的多轮报错修复/`sorry` 子目标补全轨迹与单轮精简证明合成为 **1,297 条零泄漏 REPL 验证轨迹（其中 637 条为 2–3 轮多轮修复）**，**100% 剥离异构 `reasoning_content`**；
  - 经 `Qwen3.5-4B` 分词器逐 token 核验（`preserve_thinking=True`）：每个 assistant 轮次的首个计算 loss token 严格从 `<tool_call>\n<function=lean_check>...` 开始，100% 保留 `Qwen3.5-4B` 原生 `<think>` 推理与闭合能力，同时注入全部 1,297 条多轮 Lean 4.36 战术修复经验。

## 11. PyTRiO `ActorEventSubmitError` (HTTP 409) 长训重试冲突与容错分段保存（2026-12-22 10:55）

- **现象**：`lean-prover-sft-v6-64k` 首次训练（`--batch-size 16 --save-every 0`，共 82 步）平稳降至 `step 67/82`（`loss_mean = 0.155–0.198`）时，远端 `sh-06.actor.for-prod.pytrio.cn` 因单次 HTTP 超时触发 SDK 相同 `event_id` 自动重发，返回 `409 conflict: event ID already identifies another event`，因 `--save-every 0` 未落盘中间 sampler 权重。
- **双重根治方案**：
  1. 在 `pytrio_sft_train.py` 中增加 `--save-every` **仅保存轻量 sampler 权重**（不默认保存数 GB 的 `save_state`，避免存储扣费）及异常恢复兜底（若已完成过半步数时遇瞬时网络/Actor 异常，自动尝试保存当前 sampler 或回退至最近一次 mid-step sampler）；
  2. 采用 `--batch-size 20 --max-steps 60 --save-every 25`（覆盖 1,200 条样本、约 15 分钟完训，同时避免 LoRA 过拟合）。

## 12. Tickey 3×A100 `v6.0` (`2135234766809600000`) 长序列无梯度检查点 OOM 与 `kernels` Hub 429 复盘（2026-12-22 13:07）

- **实测通过项**：
  - `transformers 5.27.1 + peft 0.22.0` 环境、`Phase-1 Direct-REPL (lean_check + lean_query)`（`3.20s`）、`Preflight #2`（`logp_diff=0.00351 < 0.05`，`deltanet_grad=2.8282`，`fullattn_grad=0.8648`）及 3 卡集群 `W0 + Remote=[1, 2]` 全部一次通过。
- **暴露的两处瓶颈**：
  1. **Stage-1 SFT 长序列（`~9.5k` tokens）OOM（`79.10 GiB / 79.25 GiB`）**：虽然 `lm_head` 已按 512-token 分块且仅算 active tokens，但 `Qwen3_5TextModel` 默认 `gradient_checkpointing = False`，导致 24 层 `GatedDeltaNet` 在长序列前向中同时驻留全部 FP32 chunk 状态与三角求解中间张量（占 `~62 GiB`）。
  2. **`kernels-0.19.3` Hub 算子查询触发 HTTP 429（等待 `109s`）**：`transformers 5.27.1` 自动附带 `kernels` 包，3 个进程同时请求 `huggingface.co/api/kernels/...` 触发限流。
- **根治与预检门禁（`v6.1`）**：
  1. 在 `compute_active_token_logps`（`use_cache=False`）内显式开启 `text_backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` + `peft_model.enable_input_require_grads()`，退出时 `finally: text_backbone.gradient_checkpointing_disable()`（确保 `use_cache=True` 生成绝不冲突），并设置 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；
  2. 新增 **Preflight #3（`L = 10,240` 满长反向传播显存硬门禁）**：启动时先对 `10,240` 长度合成序列执行完整 `forward + backward`，打印并断言 `peak_vram_gb < 38.0`；
  3. 安装完 `transformers` 与 `fla-core`（本地纯 Triton GatedDeltaNet 算子）后执行 `pip uninstall -y kernels`，彻底消除 `huggingface.co/api/kernels` 网络请求与 109 秒限流等待。

## 13. Tickey 3×A100 `v6.1` (`2135242207668482048`) Eager 单条串行多轮修错吞吐瓶颈与 `B=34` 跨题左填充批量解码升级（2026-12-22 14:04）

- **实测验证成果**：
  - `v6.1` 的三重门禁全部通过（**`PREFLIGHT #3 PASS`: `10,240`-token 反向峰值显存仅 `16.80 GiB / 80 GiB`，耗时 `3.82s`**），Stage 1 SFT 顺利在 15 分钟内跑完前 `35` 步（`loss: 0.3936 -> 0.2353`，每步 `20` 条仅 `~26s`）。
- **暴露的评测/Rollout 吞吐瓶颈**：
  - 进入 `sft_v6_step35` 的 `bench_eval50` 后，`v6.1` 按“逐题串行、且 Turn 2..6 逐条 `batch_size=1` 串行生成”运行；
  - 在 `transformers 5.27.1` Python Eager 逐 token 解码下，GPU 计算远未饱和，受限于 32 层 Python 调度开销（约 `28 steps/s`，与 `B=1` 还是 `B=34` 几乎无关）；`B=1` 串行跑多轮难题导致单次 `bench_eval50` 耗时超 2 小时，挤压 Stage 2 CISPO RL 时间。
- **架构级 30× 提速方案与门禁（`v6.2`）**：
  1. 利用 `Qwen3_5TextModel` 原生左填充不变性（`create_recurrent_attention_mask` 在 `attention_mask==0` 处将 `GatedDeltaNet` 输入置零，$0$ 为无偏置 `conv1d` 与线性递推状态的精确不动点；显式传入 2D `position_ids = (attn_mask.cumsum(-1) - 1).clamp_min(0)` 保证 RoPE 位置严格零偏移），实现 **`generate_left_padded_batch` + `rollout_problems_wave_batched`（单卡并跑 `B = 34` 条跨题多轮轨迹，3 卡同时并跑 `102` 条多轮轨迹 + 4 线程并发 REPL 校验）**；
  2. 新增 **Preflight #2b（左填充长短混批 vs 单序列无填充 `logprob` 等价硬门禁）**：用 `[11-token 短 prompt（含 38 个左 pad）, 49-token 长 prompt]` 同批生成，分别与无填充单序列训练前向比对，强制断言两者 `logp_diff < 0.03`；
  3. 里程碑 `bench_eval50` 采用 `50 题 × 2 次 = 100 条轨迹`（单卡 1 个 `B=34` 批次，`max_turns=4, max_tok=3072`，约 **6–7 分钟/轮**），完整走完 SFT 35/55/75 消融 + **12 代多轮 CISPO 强化学习（每代 `72` 条 3 轮轨迹仅 ~6 分钟）** + 终轮 `50 题 × 4 次` 竞赛预算终检。


---

## 14. Tickey 3×A100 `v6.2` (`2135257758990086144`) 强化学习跃升复盘、`official_train10` 域差距根因与 Stage-3 长上下文批显存门禁（2026-12-22 21:05）

- **实测里程碑成果（`g-u040a622a-rsi-v5-trajs:6`，`ablation_scoreboard.json`）**：
  - 7 轮 `bench_eval50` 全量多轮评测与 8 代 Multi-Turn Exact-CISPO RL 完整跑通并落盘 `best_adapter/`（`185.8 MB`）：
    - 参考基线 `sft_v4`：`Mean = 20.0%`，`Pass@1 = 20.0%`，`minif2f_val40 = 25.0%`；
    - `sft_v6_step75`（1-epoch 余弦退火最优 SFT）：`Mean = 31.0%`，`Pass@1 = 28.0%`，`Any@2 = 40.0%`，`val40 = 38.75%`，`trunc = 71.0%`；
    - **`cispo_gen2`（+2 代在线多轮 CISPO RL，Mean 冠军，已持久化于 `best_adapter/`）**：**`Mean = 36.0%` (`+16%`)，`Pass@1 = 36.0%` (`+16%`)，`val40 = 45.0%` (`+20%`)**，截断率从 **`71.0%` 骤降至 `20.0%`**（`avg_gen_tokens = 2,951.4`）；
    - **`cispo_gen8`（自动回滚 + `lr = 7.35e-6` 精修，Any@2 冠军）**：`Mean = 35.0%`，`Pass@1 = 36.0%`，**`Any@2 = 42.0%`（`val40` Any@2 达 `52.5%`）**；
    - 累计收获 **`59` 条 100% REPL 验证的 `Qwen/Qwen3.5-4B` 原生 `<think>` 自博弈黄金轨迹**（其中 16 条来自 `official_train`）。
- **暴露的三处核心差距与根因**：
  1. **`official_train10` 仍为 `0 / 10`（与 `minif2f_val40` `45%–52.5%` 形成鲜明域差距）**：
     - 对留内 `293` 道 `official_train` 源码审计发现：全部 `1,474` 条 SFT+Golden 轨迹中 **`lean_query` 调用数为 `0 / 1,474`（0%）**，而 `official_train` 涉及 `1,168` 个专用 Mathlib v4.36 引理标识符（如 `Finset.sum_sub_distrib`、`Int.natAbs_dvd_natAbs`、`HasDerivAt`）；模型遇到陌生引理不会用 `#check` / `exact?` 查询，只能盲猜报错；
     - `official_train` 中超半数含多层缩进 `have` 子引理（中位长度 `918` 字符，`p75 = 1,768` 字符），纯从零采样在 $G=6$ 下频繁出现 `0 / 6 proved` 稀疏奖励死区。
  2. **CISPO Gen 4–6 在 `lr >= 1.05e-5` + `-0.10` 截断惩罚下过度压缩 `<think>`**：`cispo_gen2` 已将 `<think>` 压缩至最优甜点（`~2.6k–2.9k` tokens，截断率 `20%`），继续施加 `0.08` 短文本奖励与 `-0.10` 惩罚把生成长度压到 `1,357` tokens（`gen 6` `Mean = 27.0%`）。
  3. **Stage-3 终测（`max_seq = 13,312`）沿用 `max_gpu_batch = 34` 触发末段批 Prefill OOM（`elapsed = 17,847s, master_rc = 1`）**：`B = 34` 在 `11k` 以内安全，但扩至 `13.3k` 时批 KV 缓存与预填充工作区超出剩余显存。
- **V7 硬核根治方案与独立预检门禁（`v7_rl_pkg`）**：
  1. **直接热启动 `cispo_gen2`（`g-u040a622a-rsi-v5-trajs:6/best_adapter`）+ Preflight #0 `lora_B` 范数硬断言（`lora_b_norm > 0.1`）**：跳过重复从零 SFT，直接站在 `36.0%` 冠军权重上进化，并移除短文本长度惩罚、采用温和学习率（Bridge SFT `2.2e-5 -> 8e-6` 24 步，CISPO RL `9e-6`），彻底杜绝 `<think>` 过度压缩；
  2. **启动期 12-REPL 实测合成 `v7_synth_official.py`（仅用留内 `293` 道 `official_train`，严格零泄漏）**：
     - 真实 REPL 执行 `#check` 与近邻未知标识符报错构造 **`lean_query` 查引理 + 修错轨迹**（`preserve_thinking=True`）；
     - 缩进感知解析任意层级 `have ... := by` 并经真实 `lean_check(allow_sorry=True)` 验证无错 `incomplete` `goals`，构造**多步 `sorry` 骨架补全轨迹**与 **`Tier 1 -> Tier 2 -> Tier 3` 逆向课程前缀 RL 状态**（前缀 `active_mask=False`，与正式推理对话模板 100% 同构，由 **Preflight #2c** 校验前缀 logprob 误差 `< 0.05`）；
  3. **自适应批上限 + Preflight #4 批解码显存门禁**：`max_total_seq_len > 11500` 时强制 `max_gpu_batch <= 14`，并在启动期实测 `B = 14, S = 7,168` 左填充预填充+解码峰值显存 `< 55 GiB`；同时核对 `topics/lean_prover.md` 第 29 条（同轮所有作答保持统一推理参数 `temperature=0.6, top_p=0.95`）与 `Qwen3.5` 模板规则（工具循环内不插入额外 `user` 消息以免剥离历史 `<think>`）。


---

## 15. Tickey 4×A100 `v7.0` (`2135405481882025984`) `official_train10` 破冰与 `lean_query` 奖励黑客根因复盘（2026-12-23 17:07）

- **实测里程碑成果（`g-u040a622a-rsi-v5-trajs:7`，`status: "succeeded"`, `master_rc = 0`, 零 OOM）**：
  - `v7_init_cispo_gen2`（热启动基线，5 轮/4k）：`mean = 31.0%`, `pass@1 = 36.0%`, `any@2 = 36.0%`, `train10 = 0/10`, `val40 = 38.75%`, `queries = 0`, `trunc = 27.0%`；
  - **`v7_bridge_sft_step24`（V7 冠军，5 轮/4k）**：`mean = 32.0%`, `pass@1 = 30.0%`, **`any@2 = 40.0%`**, `val40 = 40.0%`, `queries = 50`, `trunc = 21.0%`；
  - `v7_cispo_gen2`（触发自动回滚）：`mean = 22.0%`, `queries = 161`（`W0` Turn 1 为 `26/26` 全查引理！）；
  - `v7_cispo_gen4`（回滚 + `lr = 6.75e-6`）：`mean = 31.0%`, `any@2 = 40.0%`, `queries = 156`, `trunc = 19.0%`；
  - **`v7_cispo_gen6`**：**`mean = 32.0%`**, **`pass@1 = 32.0%`**, **`any@2 = 40.0%`**, `val40 = 40.0%`, `queries = 199`, **`trunc = 13.0%`**；
  - **`FINAL_CONTEST_BUDGET_v7_bridge_sft_step24`（`50×4 = 200` 条轨迹，`turns=7, max_tok=5120, B=13`）**：**`mean = 33.0%`**, **`pass@1 = 32.0%`**, **`any@4 = 42.0%`**, **`val40 = 40.62%`**, **`official_train10 = 1/10 (train_280, mean = 2.5%)`！**；
  - 产出 **`111` 条** 100% REPL 验证原生 `<think>` 自博弈黄金证明（V7 新增 **`+52` 条**）+ **`779` 条** 真实 REPL 合成的 `lean_query`（`511`）+ `have ... := by sorry`（`268`）多步工具 SFT 轨迹。
- **唯一核心瓶颈与 V8 根治方案（`rsi-v8-clean-cispo-4gpu`）**：
  1. **消除 `lean_query` 奖励黑客**：V7 在 `0/6` 破平局时给 `informative_lean_query` 额外 `+0.06` 正奖励，且 Bridge SFT 混入了 `proactive`（首轮不写证明先 `#check`）的 `2` 轮轨迹，导致模型首轮习惯性刷 `lean_query`（`gen 2` 与 `gen 6` Turn 1 `proved = 0/26`）。
     - **V8 硬修复**：
       - **Phase 1 RFT 过滤**：**100% 剔除 `v7_real_lean_query_proactive`**，仅保留 **反应式** `v7_real_lean_query_error_repair`（先 `lean_check` 报错再 `lean_query` 修复）+ `have-sorry` 子目标骨架 + **高权重重放全部 `111` 条原生 `<think>` 黄金证明（占 batch `60%`！）**；
       - **Phase 2 奖励函数**：**`lean_query` 破平局奖励严格归零（`0.0`）！** 若失败轨迹首轮调用 `lean_query` 且整条轨迹 `lean_check` 次数为 `0`，轻罚 `-0.03`；仅奖励真实 **`proved` (`+1.0`)** 与 **`0/6` 时无错 `have` 子目标骨架（`<= 0.15`）**。
  2. **零重复合成 + 直接挂载 `g-u040a622a-rsi-v5-trajs:7`**：直接从 `/trisol/input` 热启动 `v7_bridge_sft_step24` (`best_adapter`)、秒级加载 `rl_v7_onpolicy_golden_trajs.jsonl.gz`（`111` 条）和 `synth_v7_sft_trajs.jsonl.gz`（`779` 条），省掉 Windows `res pull` 阻塞；仅用 12-REPL 快速生成 `Tier 1 / Tier 2` 逆向课程状态（`~50s`）。
  3. **稳健超参与 `official_train10` 加权选优**：Phase 1 `24` 步（`lr = 1.6e-5 -> 6e-6`），Phase 2 温和 `lr = 6.0e-6`（`mu = 2, eps_high = 0.20`），并提高 `official_train10` 破冰权重（`mean + 0.8 * train10_any_solved`）。

## 16. V8 实测完整战果（`2135669238868738048`，`rsi-v8-clean-cispo-4gpu-v2`，`4×A100` on `c3`）

- **目标与设计**：直接挂载 V7 产出资源 `g-u040a622a-rsi-v5-trajs:7`（绕过 Windows `res pull` `ECONNRESET`），过滤全部 `266` 条主动 `lean_query` 垃圾轨迹，保留 `golden=111`, `reactive_query=245`, `subgoal_sorry=268`；重建 `494` 条 Reverse-Curriculum 状态（`98.7s`）。并将 `lean_query` tie-breaker 奖励清零（`0.0` + spam 惩罚 `-0.03`）。
- **Preflight 全绿**：`#0` Warm-Start `496` 张量（`lora_a_norm=705.04`, `lora_b_norm=39.58`），`#2/#2b/#2c` `short=0.00252`, `cur=0.00828`, `deltanet_grad=18.107`。
- **完整评测矩阵（零泄漏 `bench_eval50`）**：
  - **`v8_init_v7_champion`（V8 冠军，受回滚保护）**：**`mean=35.0%`**, `pass@1=34.0%`, `any@2=38.0%`, **`train10=5.0% (1/10 ['train_280'])`**, **`val40=42.5%`**, `queries=46`, `trunc=21.0%`（`1397.0s`）。
  - `v8_rft_step24`（`9/16` golden 过采样微调 → 轻度过拟合，触发 `[RFT Guard]` 自动回滚）：`mean=30.0%`, `pass@1=28.0%`, `any@2=34.0%`, `train10=0.0%`, `val40=37.5%`, `queries=38`, `trunc=30.0%`（`1215.9s`）。
  - `v8_cispo_gen2`（零查询奖励根治首轮 spam：`queries: 46 -> 18`）：`mean=30.0%`, `pass@1=32.0%`, `any@2=36.0%`, `val40=37.5%`, `queries=18`, `trunc=15.0%`（回滚，`lr=4.5e-6`）。
  - `v8_cispo_gen3`：`off_scratch=1/6`, `new_golden=+3 (tot=122)`。
  - `v8_cispo_gen4`：`tier1_2=3/6`, `new_golden=+2 (tot=124)`；评测 `mean=30.0%`, `queries=28`, `trunc=23.0%`（回滚，`lr=3.37e-6`）。
  - `v8_cispo_gen5`：`tier1_2=4/6`（66.7% 历史新高！），`max_ratio=2.927`, `tot=124`。
  - `v8_cispo_gen6`：`mean=32.0%`, `pass@1=32.0%`, `any@2=36.0%`, `val40=40.0%`, **`queries=13`**, `trunc=19.0%`（回滚，`lr=3.0e-6`；剩余 `911s < 3000s`，干净退出 RL 进入 Phase 3）。
  - **`FINAL_CONTEST_BUDGET_v8_init_v7_champion`（`50×4=200` 轨迹，`turns=7`, `max_tok=5120`, `B=13`, `5130.0s` = `85.5m`）**：`mean=31.0%`, `pass@1=28.0%`, **`any@4=42.0%`**, **`train10=2.5% (1/10 ['train_280'])`**, `val40=38.12%`, `queries=155`, `trunc=21.0%`。
- **总产与核心结论**：
  - 作业 `rc=0 reason=ALL_DONE`，总耗时 `22,224s`（`6.17h`），零 OOM，最终状态 `succeeded`。
  - **资源导出核查（已修正）**：`g-u040a622a-rsi-v5-trajs:8` 是失败的 `v1` 导出（仅 6 文件 / 1.3 MB）；**V8 `v2` 的完整产出实际已安全登记在 `g-u040a622a-rsi-v5-trajs:9`（`27 files, 188.4 MB`）**，包含完整冠军 `best_adapter`（`185.8 MB`）及全部 **`124` 条** REPL 验证 golden proofs（`rl_v8_onpolicy_golden_trajs.jsonl.gz`, `89 KB`）。V7 的 `synth_v7_sft_trajs.jsonl.gz` 仍在 `g-u040a622a-rsi-v5-trajs:7`（`31 files, 189.4 MB`）。
  - **三次独立复现验证**：`v7_bridge_sft_step24` 是当前绝对稳健冠军（5t/4k `32.0% / 35.0%`, 7t/5k **`any@4=42.0%` 且稳定解出 `official_train10` 的 `train_280`**）；相比已上榜基线（`20.0%`，`train10=0/10`，榜单 `1.625`），本地实力提升 **`+12% to +15%` 绝对值（`~1.6×–1.75×`）**。
  - **两个关键工程教训**：
    1. 将 `lean_query` tie-breaker 奖励清零彻底治好了首轮 `lean_query` 刷分（`queries: 161–199 -> 13–28`）。
    2. 对 `111` 条 golden proofs 做 `9/16` 重度过采样（`v8_rft_step24`）会导致过拟合掉分（`35.0% -> 30.0%`）；最终单次 PyTRiO SFT **必须控制 golden 上采样倍率在 `2×` 左右**，保持 `sft_v6 + reactive_query + have_sorry` 的多样性。

## 17. V9 Hard-Mathlib 分层蒸馏完整战果（`2135982939496775680`，`1×A100` on `c3`）

- **根因诊断（对比 `official_train` `n=303` 与 `sft_v6` 外部子集 `n=574`）**：
  - `official_train` 平均证明长 `1,401` 字符（`omega=51.2%`、`Finset=30.0%`、`calc=25.4%`、`induction=21.8%`、`Set.=17.2%`、`Polynomial=4.0%`、`ZMod=2.6%`、`Matrix=2.0%`）。
  - `sft_v6` 外部子集里 **`Polynomial=0%`、`ZMod=0%`、`Matrix=0.3%`、`Nat.Prime=0.5%`、`Finset=1.6%`、`Set.=1.4%`、`calc=2.8%`**，而 **`linarith=73.9%`**。
- **零泄漏挖掘 + Lean 4.36.0 真机验证（`280.6s`，`pool=12`）**：
  - 从 `26,711` 条 Goedel 证明中剔除 `11` 条潜在泄漏与 `6,654` 条重复后精选 `1,800` 条候选（均长 `788.9` 字符）。
  - **Lean 4.36.0 + Mathlib v4.36.0 真机验证通过**：**`662 / 1,800 (36.8%)`**（剔除 `1,138` 条失效旧证明）+ **`171` 条真机验证 `have ... := by sorry` 子目标轨迹** + **`171` 条逆向课程状态**（`official=496 + hard_goedel=171 -> 667`）。
  - **稀缺域真机新增**：`omega=294`, `sum=162`, `induction=125`, `Set.=81`, `calc=49`, `Nat.Prime=46`, `Finset=36`, `aesop=25`, `Continuous=24`, `Polynomial=19`, `Matrix=19`, `ZMod=11`, `Complex.=9`。
- **实测评测结果（零泄漏 `bench_eval50`，`50×2`，`5t/4k`，`B=26`）**：
  - `v9_init_v7_champion`：**`mean=33.0%`**, `pass@1=32.0%`, `any@2=36.0%`, `train10=0.0% (0/10)`, **`val40=41.25%`**, `queries=60`, `trunc=23.0%`（`5181.6s`）。
  - `v9_hard_mathlib_sft_step24`（`loss: 0.1594 -> 0.2003`, `gnorm=0.275–0.505`）：`mean=32.0%`, `pass@1=32.0%`, `any@2=36.0%`, `train10=0.0% (0/10)`, `val40=40.0%`, **`queries=22`（−63%，史上最干净 SFT 工具调用！）**, `trunc=26.0%`（`4945.4s`）。
  - `step 25..48` 顺利训完（`step 40 loss=0.1432`, **`step 48 loss=0.1467`**, `gnorm=0.364`），进入 `step48` 评测后在 `elapsed=12,822s` (`3.56h`) 触发 `MASTER_NONZERO_RC` 退出（`step48` 未完成评测，但所有验证资产已完好保存）。
- **已持久化资产**：**`g-u040a622a-rsi-v5-trajs:11`（`26 files, 188.8 MB`）**，包含完整冠军 `best_adapter`（`185.8 MB`）+ `hard_goedel_verified_direct_v9.jsonl.gz`（`213 KB` / `662` 条）+ `hard_goedel_verified_subgoal_v9.jsonl.gz`（`67 KB` / `171` 条）+ `hard_goedel_verify_stats_v9.json`。
- **工程踩坑记录**：
  1. Python `open(p, 'wb').write(open(p, 'rb').read())` 会先截断文件为 `0` 字节（导致 `v2`/`v3` 空脚本秒退）→ 今后务必先读入变量再写回，并在提交脚本中强制断言 `size > 9000` 与 `cmd_len > 10000`。
  2. `PREFLIGHT #2` 必须使用 V8 的 `.mean() < 0.05`（`.max()` 在长多轮前缀 bf16 下为 `0.113`）。

## 18. V10 `4×A100` 完整战果（`2136058077638565888`，`rsi-v10-hard-mathlib-4gpu`，`c3`）

- **全流程零 OOM、`rc=0 reason=ALL_DONE`、`18,867s`（`5.24h`）**。
- **16 进程真机验证（`204.0s`）**：**`663 / 1,800 (36.8%)`** Hard-Mathlib 直接证明 + **`173` 条**子目标轨迹 + **`667` 条**逆向课程状态（`official=494 + hard_goedel=173`）。
- **零泄漏 `bench_eval50` 全纪录（`50×2`, `5t/4k`, `B=26`）**：
  - `v9_init_v7_champion`：**`mean=35.0%`**, `pass@1=34.0%`, `any@2=38.0%`, **`train10=5.0% (1/10 ['train_280'])`**, **`val40=42.5%`**, `queries=46`, `trunc=21.0%`（`1420.9s`）。
  - `v9_hard_mathlib_sft_step24`：`mean=32.0%`, `pass@1=30.0%`, `any@2=36.0%`, `train10=0.0%`, `val40=40.0%`, `queries=20`, `trunc=22.0%`（`1326.2s`）。
  - `v9_hard_mathlib_sft_step48`：`mean=34.0%`, **`pass@1=36.0%`（新高）**, `any@2=40.0%`, **`train10=5.0% (1/10 ['train_280'])`**, `val40=41.25%`, **`queries=15`（−67%）**, `trunc=29.0%`（`1316.2s`）。
  - `v9_cispo_gen2`：`mean=34.0%`, `pass@1=34.0%`, **`any@2=42.0%`（新高）**, **`train10=5.0% (1/10 ['train_280'])`**, `val40=41.25%`, **`queries=15`（−67%）**, `trunc=22.0%`（`1296.6s`）。
  - **`FINAL_CONTEST_BUDGET_v9_init_v7_champion`（`50×4=200` 轨迹，`7t/5k`, `B=13`, `5787.6s`）**：`mean=33.0%`, `pass@1=34.0%`, **`any@4=46.0%`（历史新高！+4% vs V7/V8 `42.0%`！）**, **`train10=2.5% (1/10 ['train_280'])`**, `val40=40.62%`, `queries=117`, **`trunc=20.5%`**。
- **Phase 2 挖掘 golden proofs 爆发**：`gen 1: +17 (26/96)`、`gen 2: +7 (15/96)`、`gen 3: +12 (30/96)`、`gen 4: +8 (14/96, trunc=7!)` → 累计 **`155` 条（`+44` 新发现）**。
- **最终 PyTRiO 过夜训练已启动（2026-12-25 00:34）**：`train_sft_v10_ultimate.jsonl`（`2,891` 条零泄漏验证轨迹，`723` 步，`11.40M` tokens），SwanLab 实时曲线：`https://swanlab.cn/@xingyuan/rsi-ai4s-2026-lean/runs/3q5m0cda`。
