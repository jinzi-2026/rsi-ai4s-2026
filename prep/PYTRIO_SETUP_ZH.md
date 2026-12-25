# PyTRiO 配置状态（2026-12-20，2026-12-21 更新）

- API Key 已通过 `trio login` 验证并保存到 `~/.pytrio/config.toml`。
- `trio status`：connected，用户 `xingyuan`，工作空间 `xingyuan (workspace_t3an9zpgeycb)`，profile `(default)`。
- 已把 `PYTRIO_API_KEY` 写入 Windows 用户级环境变量；但已经运行的 DSH/tool 进程不会继承新的用户环境变量。
- 在当前 shell 中加载 key（不打印 key）：

  ```powershell
  . "D:\vibe math\rsi-ai4s-2026\prep\set_pytrio_env.ps1"
  # 运行 trio / pytrio SDK 时建议同时清掉代理环境变量：
  . "D:\vibe math\rsi-ai4s-2026\prep\set_pytrio_env.ps1" -Direct
  ```

  如果当前 PowerShell 执行策略阻止 dot-source，改用：

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -Command ". 'D:\vibe math\rsi-ai4s-2026\prep\set_pytrio_env.ps1' -Direct; D:\miniconda3\Scripts\trio.exe status"
  ```

- 本机 `trio` 曾报 `httpx.InvalidURL: Invalid port: ':1]'`，原因是 `NO_PROXY` 中包含 `[::1]`；`-Direct` 清空代理变量后可正常登录/查询。
- **2026-12-21 更新：** PyTRiO 账户已充值并通过网页兑换 100 元代金券；欠费已清除，可用余额为正（具体数值见 PyTRiO 网页的「充值与账单」）。`trio status`、`trio models` 均已实测成功。
- 实测可用模型：
  - `Qwen/Qwen3.5-4B`（64K，trainable/sampleable）
  - `Qwen/Qwen3.5-4B:peft:256k`（262K，trainable/sampleable）
  - `Qwen/Qwen3.8-27B`、`Qwen/Qwen4-35B-A3B`（均 trainable/sampleable）
- **Clash 修复：** `pytrio.com` 曾因 Clash 的 global 模式和代理节点 TLS 重置而无法连接；已在 Clash 中加入 `pytrio.com` / `pytrio.cn` / `rsi-judge.115.zone` 的 DIRECT 规则并切到 rule 模式。详见 `CLASH_FIX_2026-12-21.md`。如果之后切回 global 模式，PyTRiO 会再次走代理并可能失败。
- 代金券兑换码不能通过 API Key 兑换（`POST /api/workspaces/<id>/vouchers/claim` 返回 401）；已通过已登录的 PyTRiO 网页完成兑换，网页显示代金券 100 元已入账。
- 基础 Agent 的 `PYTRIO_API_KEY` 用于调用 `https://pytrio.com/api/openai/v1`；本地 Lean workspace 仍未完成（`rsijudge prepare lean_prover` 在本机网络中断；A100 上的 v3 已跑通 Lean 4.36.0 + Mathlib v4.36.0 smoke test，Goedel 批量验证脚本仍需修复）。
- **SwanLab：** 2026-12-21 已登录成功，凭据保存在 `~/.swanlab/.netrc`（不记录密钥内容）；`swanlab.init` 可用于正式训练记录。
- **Route A（PyTRiO SFT）dry-run：** 官方 `train.jsonl` 303 条，3 个工具，1 epoch = 76 步，估算总 token 约 1.0M；`pytrio_sft_train.py` dry-run 已通过，尚未加 `--run` 启动训练。

> 不要把 API Key 或代金券兑换码写进 git、README 或压缩包。上面只记录配置位置与已知问题。
