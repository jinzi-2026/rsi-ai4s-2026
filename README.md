# rsi-ai4s-2026 数学赛道资料交付

目标：为「AI4S 后训练挑战赛」数学赛道（`lean_prover` / 形式化定理证明）准备资料，交给后续 Agent 使用。

- **交付目录：`handoff/`**
- **可分发压缩包：`ai4s-2026-math-track-handoff.zip`**（330,336 bytes，SHA-256 `da66bbbec84035a2f8de03497153e90a9fea478f252e40aedd634b70674c7488`）
- 详细说明：`handoff/README.md`
- **无凭证准备方案与旧实验复用**：`PREP_PLAN_ZH.md`（本地代理数据见 `prep/`）

## 状态

- 官方公开资料包 `ai4s-kit.zip` 已下载并通过 SHA-256 校验。
- `rsijudge 0.1.4`、`pytrio 0.2.13`、`swanlab 0.10.7` 已安装到 `D:\miniconda3`；`elan/lake/lean` 已存在。
- **队伍令牌已生成并保存**到 `~/.rsijudge/credentials.json`（`rsijudge login` 已完成；令牌不写入仓库）。
- **赛道数据包已下载**到 `handoff/ai4s-kit/data/lean_prover/`：版本 1.1.1，train 303 题、test 100 题，含 workspace 模板。**test.jsonl 只用于官方评测，禁止用于训练。**
- `rsijudge prepare lean_prover`：约 5 GB Mathlib 缓存 + Lean REPL，正在重试；本机网络不稳定，建议在 A100 节点执行。
- 已提供一键脚本：`handoff/scripts/setup_math.ps1`。

## 目录

```text
rsi-ai4s-2026/
├── handoff/                         # 给 Agent 的干净交付包
│   ├── README.md                    # 完整交接说明（状态、命令、规则、清单）
│   ├── announcements.md             # 平台公告全文（截至 2026-12-14）
│   ├── leaderboard_lean_prover.md   # 数学赛道排行榜快照
│   ├── requirements.txt
│   ├── ai4s-kit/                    # 官方资料包（guide/sdk/topics/agents）
│   ├── metadata/                    # 平台公开 API 返回（site/topics/公告/榜单 JSON）
│   ├── downloads/                   # ai4s-kit.zip + rsijudge wheel
│   └── scripts/setup_math.ps1       # 登录/下载/prepare 脚本
└── ai4s-2026-math-track-handoff.zip # handoff/ 的压缩包
```

> 注：`data/lean_prover` 目前不存在（未登录下载）；`.gitignore` 已排除 `data/`、`outputs/`、`mathlib-cache/` 和凭证文件。不要把队伍令牌写入任何文件或提交到 git。
