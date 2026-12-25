# 本地代理数据（无队伍令牌也可搭建）

这些数据来自 agnes-rsi 已有实验，**不是官方赛道数据**。正式数据下载后，请用
`data/lean_prover` 的官方文件替代，测试题永远不要进入训练。

## 文件

| 路径 | 内容 |
| --- | --- |
| `data/minif2f_test/train.jsonl` | miniF2F test 去注释后 226 条（`id/statement/statement_zh`） |
| `data/minif2f_valid/train.jsonl` | miniF2F valid 去注释后 231 条 |
| `data/goedel_sft/train.jsonl` | Goedel 证明 29,632 条（带 `reference_proof`，已剔除与 miniF2F test/valid 的 5 条重叠） |
| `data/goedel_sft/removed_minif2f_overlaps.json` | 被剔除的 5 条记录 |

- `statement` 统一规范为以 `:= by sorry` 结尾；官方插件用 `Spliced` 把模型给出的
  `:= by` 后的策略块拼回原定理。
- `goedel_sft` 的 `header` 是原始 Goedel 训练时的 import/open（含 `Aesop`、`Topology`、`Rat`）。
  官方 lean_prover 环境固定为：
  `import Mathlib; set_option maxHeartbeats 400000; open Real Nat Finset BigOperators`。
  因此移植 Goedel 时要单独检查 header 差异，必要时过滤在该 header 下不能编译的样本。

## 用官方 SDK 验证数据（不需要 Lean）

```powershell
D:\miniconda3\python.exe -X utf8 -c "
import sys; sys.path.insert(0, r'D:\miniconda3\Lib\site-packages')
from rsijudge import Env
env = Env('lean_prover', mode='train',
          data_dir=r'D:\vibe math\rsi-ai4s-2026\prep\data\minif2f_test',
          attempts=1, record=False)
print(env.topic.name, env.attempts_per_task,
      [t['function']['name'] for t in env.tool_schemas])
"
```

已实测输出：`lean_prover 1 ['lean_check', 'lean_query', 'submit']`。

## 用官方基础 Agent 跑本地代理评测

前提：Lean 4.36.0 + Mathlib v4.36.0 + REPL 的 workspace 已由
`rsijudge prepare lean_prover` 准备好；并有一个 OpenAI 兼容的模型接口
（PyTRiO API Key，或本地 vLLM/SGLang 的 `--base-url`）。

```powershell
cd "D:\vibe math\rsi-ai4s-2026\handoff\ai4s-kit"
$env:RSIJUDGE_LEAN_WORKSPACE = "D:\vibe math\rsi-ai4s-2026\handoff\ai4s-kit\data\lean_prover\workspace"

D:\miniconda3\python.exe agents\lean_prover\run.py `
  --mode train `
  --data-dir "D:\vibe math\rsi-ai4s-2026\prep\data\minif2f_test" `
  --workers 1 --attempts 1
```

训练模式下 `Env` 不检查 SDK/插件/数据版本，因此 `data` 版本显示 `local-proxy` 也能运行；
正式测试模式必须使用官方数据包并通过版本校验。

## 重新生成

```powershell
D:\miniconda3\python.exe -X utf8 convert_datasets.py
D:\miniconda3\python.exe -X utf8 audit_overlap.py
```

## 静态预筛 + 官方格式 Tool-Call SFT 构造（2026-12-19 新增）

- `verify_goedel_header.py`：复用 `rsijudge.topics.lean_prover.lean` 的官方规则：
  - `--static-only`（本机 1 秒完成）：对 Goedel 29,632 条做静态预筛，**通过 26,711 条（90.14%），剔除 2,921 条**（其中 2,911 条含官方禁用反引号 `` ` ``、8 条含 `axiom`、2 条含双引号 `"`），结果在 `data/goedel_static_checked/`。
  - 完整 Lean 模式（放到 Tickey / Lean 4.36.0 节点执行）：使用比赛固定 header 单进程逐条编译并校验 `#print axioms`，支持 `--workers` 与 `--resume`：
    ```bash
    python3 -X utf8 verify_goedel_header.py \
      --input data/goedel_sft/train.jsonl \
      --out-dir data/goedel_verified_436 \
      --workers 16 --timeout 120 --resume
    ```
- `build_toolcall_sft.py`：把证明 JSONL 转成与官方 `agents/lean_prover/run.py` + `prompts/system.md` + `Env.tool_schemas` 完全对齐的多轮 OpenAI function-calling SFT 轨迹（也支持 `--repairs` 混入报错修复多轮轨迹）：
  - 已生成 `data/goedel_toolcall_sft/train.jsonl`（26,711 条）与 `data/goedel_toolcall_sft/tools.json`（3 个工具 schema），并已全量校验 JSON 与 `tool_call_id` 配对。
