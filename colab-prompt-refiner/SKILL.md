---
name: colab-prompt-refiner
description: 当需要基于参考图反推或用中文多轮润色 ComfyUI（Flux/HunyuanVideo/Wan）英文自然语言提示词、无灵感批量生成/裂变提示词、查看离线灵感池或启停远端 Colab 视觉推理会话时使用。通过 Colab CLI 在无头 llama-server 上运行 abliterated VLM，零网页操作、不挂 Drive、不用公网穿透。
---

# colab-prompt-refiner

把本机 Agent 对话窗口当 Chat UI，远端 Google Colab GPU 仅作无头 `llama-server`（OpenAI 兼容接口，只绑 VM 内 `127.0.0.1:9931`）。核心脚本 `scripts/colab_vlm.py` 只需本机 Python 3 + `colab` CLI（OAuth 已登录）+ 可选 Pillow（本地压缩参考图）；不依赖任何 agent harness，所有路径按脚本位置（skill 根目录）解析，不依赖 cwd。

## 工作流约定

1. 首次调用或状态不明时，先运行 `status` 检查远端会话。
2. 未启动时，向用户说明即将申请 GPU（默认 L4，预计拉取约 17.5 GB 权重需数分钟；L4 无容量时自动回退 T4 9B），确认后执行 `up`。
3. 看图反推或局部改词时调用 `ask`；更换无关参考图时加 `--reset`。直接展示脚本返回的纯英文 Prompt（在 `<<<PROMPT_START>>>` / `<<<PROMPT_END>>>` 之间）。
4. 用户说“没灵感 / 随便吐几条 / 发散几个 / 基于第 N 条裂变”时调用 `idea` 并默认落盘至 `drafts/`。纯文本批量生成很快，生成 8–15 条后主动询问用户是否执行 `down` 关机，改用 `draft` 离线浏览。
5. 用户表示“好了/够了/关机”时，必须立即调用 `down` 并回显资源释放结果。
6. 隐私与合规：严禁挂载 Google Drive；严禁用于违法内容或未授权真人 deepfake。遇到异常中断时优先尝试 `down` 并提醒用户核查 Colab `View resources`。

## 命令

在 skill 根目录（或任意 cwd）运行：

```bash
python scripts/colab_vlm.py status
python scripts/colab_vlm.py up [--gpu l4|t4|a100] [--no-vision]
python scripts/colab_vlm.py ask --image ./ref.jpg "反推这套画面的英文提示词"
python scripts/colab_vlm.py ask --image ./ref.jpg --remix "保留构图，把氛围做成原创混血"
python scripts/colab_vlm.py ask "把光线改成冷色调雨夜，其他保持不变"
python scripts/colab_vlm.py ask --reset --image ./new_ref.jpg "换一张图，重新反推"
python scripts/colab_vlm.py idea                         # 默认 8 条并保存到 drafts/
python scripts/colab_vlm.py idea --count 3 --save
python scripts/colab_vlm.py idea --theme "雨夜霓虹" --count 4 --no-save
python scripts/colab_vlm.py idea --from-draft 12 --count 2 --no-save
python scripts/colab_vlm.py draft list
python scripts/colab_vlm.py draft get 12
python scripts/colab_vlm.py draft copy 12
python scripts/colab_vlm.py down
```

输出约定：`stdout` 只放纯结果（`ask` 的 prompt 用 `<<<PROMPT_START>>>` / `<<<PROMPT_END>>>` 包裹；`idea`/`draft`/`status`/`down` 为清晰文本行），进度与调试日志全部走 `stderr`。

## 采样参数与模型路由

- `ask`（反推/多轮改词）：`temperature=0.35`、`top_p=0.85`、`min_p=0.05`、`max_tokens=1024`，system prompt 为 `assets/reverse_prompt.txt`。多轮上下文存 `.runtime/history.json`，超过 12 条消息时截断为「首轮 user+assistant + 最近 5 轮」，首轮永不丢。
- `idea`（批量吐词/裂变）：`temperature=1.0`、`top_p=0.94`、`min_p=0.06`、`presence_penalty=0.5`，system prompt 为 `assets/brainstorm_prompt.txt`，要求 JSON 数组；脚本剥离 Markdown 围栏、括号匹配提取数组、修尾随逗号/控制字符，解析失败或条数不足时自动重试补齐 1 次。
- 本地掷骰：`assets/dice.json` 六维（景别机位/空间场景/光影时间/材质状态/瞬时动态/摄影媒介）。`idea` 每条独立随机抽样；`--theme` 锁定主题其余维度随机补齐；`--from-draft ID` 按「换机位 / 换材质服饰 / 拉高情绪张力 / 改环境光影 / 转视频运镜」5 个方向循环裂变并附 2 个随机 twist；`ask --remix` 只从 dice 注入场景/光影/质感，指令要求保留原图构图与姿态。
- 参考图本地用 Pillow 压成 JPEG：长边超过 1536px 才缩到 1536px，小于 1024px 不放大（无信息增益），alpha 通道合成白底；`colab upload` 上传到远端 `/tmp/cpr_ref_<hash>.jpg`，payload 走 `/tmp/cpr_payload.json`，不经命令行参数塞 base64。

| GPU 档位 | 显存 | HF 仓库（`list_repo_files` 动态匹配，不硬编码文件名） | 量化 + mmproj |
|---|---|---|---|
| `l4`（默认） | ~22.5 GiB | `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF` | `Q4_K_M` + `mmproj`（`UD-DW-Q4_K_M.gguf` 16.55 GB + `mmproj-model-bf16.gguf` 0.93 GB） |
| `a100`（可选） | 40 GB | `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF` | `IQ4_XS`（2 个分片，共 ~31.6 GB）+ `unsloth/mmproj-BF16.gguf` |
| `t4`（回退/保底） | ~15–16 GiB | `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` | `Q4_K_M`（5.63 GB）+ `mmproj-f16`（0.92 GB） |

`up` 先请求指定 GPU（默认 L4）：L4 失败/超时自动回退 T4 并在 stderr 说明；`--gpu a100` 失败不降级；实际档位以远端 `nvidia-smi` 型号为准（`nvidia-smi` 结果含 `L4`→l4、`A100`→a100、`T4`→t4）。`--no-vision` 跳过 mmproj，用纯文本模式启动（T4 纯 `idea` 更省更快，实测 5.63 GB 下载 + 加载约 113–116s）。

## 会话与费用纪律

- 只操作本 skill 的命名会话（默认 `vlm`，可用 `COLAB_VLM_SESSION` 覆盖）；不要停止用户其他会话。同名会话已存在时 `up` 复用该 VM（幂等重装/重启），已健康时直接返回 `VLM_UP_OK (already running)`。
- `up` 在远端同时启动空闲看门狗（默认每 60s 检查 `/tmp/last_activity`，1500s = 25 分钟无请求则释放 runtime）；每次 `ask`/`idea`（以及 `up` 就绪时）都会刷新 `/tmp/last_activity`。
- 调试/测试可覆盖环境变量：`COLAB_VLM_IDLE_TIMEOUT`（秒，默认 1500）、`COLAB_VLM_WATCHDOG_INTERVAL`（秒，默认 60）、`COLAB_VLM_NEW_TIMEOUT`（`colab new` 单次等待，默认 90s）、`COLAB_VLM_UP_TIMEOUT`（bootstrap 总超时，默认 2400s）、`COLAB_VLM_HEALTH_TIMEOUT`（/health 等待，默认 900s）。生产使用务必保持默认 25 分钟。
- 远端 `llama-server` 仅绑定 `127.0.0.1:9931`，不用 `ssh -L` 端口转发（会占掉唯一的 ssh 槽），不用 ngrok/cloudflared/gradio share，不挂 Google Drive。所有推理请求由 VM 内的 `/content/cpr/remote_bundle.py infer` 发起；`remote_bundle.py` 由 `up` 自动上传到 `/content/cpr/`。
- 代理进程管理：`up` 通过 `colab ssh` 启动的远端 bootstrap、llama-server、watchdog 全部用 `start_new_session=True` + 忽略 SIGHUP 脱离 SSH 进程组；本地 `up` 轮询 `/content/cpr/up_status.json` 与日志尾部（进度写 stderr），不占用长连接。
- `down`：先经 `colab ssh` 杀 watchdog + llama-server、删除远端 `/tmp/cpr_*` 临时图/payload 和 `/content/cpr`（仅本 skill 文件），再 `colab stop -s <session>` 并复查 `colab sessions`，清本地 `.runtime/`，保留 `drafts/`。会话已被看门狗释放时 `down` 幂等清理本地状态；停止失败则保留 `.runtime/` 并退出非 0。
- 费用参考：T4 1.32 CU/hr（实测 2m26s 会话约 0.05 CU，完整 cold `up`+一次视觉 `ask`+多轮+`idea` 约 0.17 CU）；L4 约 4–5 CU/hr；A100 更高。

## 离线灵感池

- 落盘：`drafts/YYYY-MM-DD.jsonl`，每行 `{id, title_zh, tags, prompt, created_at}`，ID 跨所有 `*.jsonl` 全局递增。
- `draft list|get <ID>|copy <ID>` 完全离线，不连 Colab；`get` 只输出英文 Prompt；`copy` 用系统剪贴板（Windows 用 ctypes `CF_UNICODETEXT` 支持 Unicode，回退 `clip`；macOS `pbcopy`；Linux `wl-copy`/`xclip`/`xsel`）。
- `.gitignore` 已忽略 `drafts/`、`.runtime/`、`__pycache__/`、`*.pyc`，状态与草稿不会入库。

## 合规底线

- 仅用于合法成人向/艺术创意内容与虚构或 AI 生成的参考图。
- **严禁**用于违法内容（尤其是 CSAM）或未经授权的真人换脸 / deepfake（Colab 明令禁止 deepfake）。
- 不将参考图、提示词、日志写入云盘或第三方服务；参考图只经 `colab upload` 临时放在自己会话的 `/tmp/`，`down` 时清除；远端不启用任何公网隧道。

## 实测踩坑与运行记录（2026-12-29 真机验收）

- **L4 容量**：本机账号当日两次 `colab new --gpu L4` 均被 Colab 后端以 `HTTP 503 while allocating L4` 拒绝（约 196s 后返回）；默认 90s 等待会先超时然后自动回退 T4。L4/A100 的 HF 文件名已用 `list_repo_files` 实测动态匹配到（见上表），但受后端 L4 容量限制未能在 L4 上执行模型；完整真机流程在 **Tesla T4** 上验证通过。若 L4 有容量，`up --gpu l4` 即按上表 27B 路径执行（下载量约 17.5 GB，预计数分钟）。
- **llamaup 安装**：`curl -fsSL https://raw.githubusercontent.com/keypaa/llamaup/main/install.sh | bash -s -- --no-rc` 在 T4 上成功，下载 `llama-v1.2.0-linux-cuda12.4-sm75-x64.tar.gz`（约 1.2 GB）并校验 SHA256，安装到 `/root/.local/bin/llama-latest-sm75/`（wrapper `/root/.local/bin/llama-server`，稳定软链 `/root/.local/bin/llama-current`）；`llama-server --version` = `version: 1.2.0-dev (build 13368, commit 7b923e60a)`。
- **启动参数**：`llama-server -m <model> --mmproj <mmproj> --host 127.0.0.1 --port 9931 -ngl 99 -c 8192 --jinja --reasoning-budget 0`。`--reasoning-budget` 是按 `--help` 动态探测后加入的（旧版无此 flag 会自动省略）。启动日志确认 `loaded multimodal model ... mmproj-f16.gguf`、`listening on http://127.0.0.1:9931`；`nvidia-smi` 显示 `Tesla T4, 6735 MiB / 15360 MiB`（9B Q4 + mmproj + 8K 上下文全量 GPU offload）。日志默认 verbosity 不打印逐层 offload 行，GPU 生效以 `-ngl 99` 进程 cmdline + `nvidia-smi` 显存占用为证据。
- **跨进程存活**：`up` 返回后另起独立 `colab ssh -s vlm -- curl http://127.0.0.1:9931/health` 返回 `{"status":"ok"}` / `HTTP_CODE=200`，llama-server PID 与看门狗在独立 SSH 调用后仍存活。
- **thinking 关闭**：请求体带 `chat_template_kwargs: {"enable_thinking": false}`，服务端 `--reasoning-budget 0`；实测全部 `ask`/`idea` 响应 `reasoning_len=0`、`finish_reason=stop`。脚本另外对返回文本剥除 thinking 块和 `<|...|>` 特殊标记、Markdown 围栏、包覆引号和常见前缀，双保险。
- **耗时实测（Tesla T4，cold bootstrap）**：`colab new` T4 5–6s，SSH ready 5–14s，远端 `up` 总耗时 131–139s（Vision 含 mmproj；其中 llamaup 安装 36–66s、5.63 GB + 0.92 GB 下载约 27–40s（HF CDN 波动）、模型加载 30s）；`--no-vision` 119–122s。视觉 `ask`（1546×1213 → 346 KB JPEG，约 2000 prompt tokens）推理 15.9s / 墙钟 19.5s；纯文本追问 12.2s / 12.4s；`idea --count 3` 16.3s / 23.5s；`idea --from-draft 1 --count 2` 13.6s / 20.5s；`idea --count 1 --no-vision` 6.4s。
- **看门狗释放的真实机制（重要）**：SSH 非交互进程不继承内核环境变量 `TBE_RUNTIME_ADDR`，直接 `from google.colab import runtime; runtime.unassign()` 会因找不到运行时管理服务而失败；此时若退而 `shutdown -h now` 把 VM 停掉，Colab 会话会卡在 `Status: IDLE` 且 `Active assignments: 1` 继续按 1.32 CU/hr 计费（实测确认）。正确做法：从 `/proc/1/environ`（或任意进程 environ）读出 `TBE_RUNTIME_ADDR`（实测 `172.28.0.1:8011`），由独立进程 `POST http://<addr>/unassign`。实测 `COLAB_VLM_IDLE_TIMEOUT=90` / `COLAB_VLM_WATCHDOG_INTERVAL=15`：`idle=93s` 触发 `IDLE_TIMEOUT_REACHED` → `POST http://172.28.0.1:8011/unassign -> status=200` → `colab sessions` 立即清空（`Pruned 1 stale local session(s)`，`No active sessions found on server`），`colab usage` 变为 `Usage rate: 0.00/hr` / `Active assignments: 0`。脚本保留 `/unassign` 失败后的兜底（含 `shutdown`），但正常路径不应走到兜底。测试后代码默认值已恢复为 1500s / 60s。
- **CLI 差异与注意**：`colab` 0.8.1 无 `--version`；`colab new -s NAME --gpu L4|T4|A100` 支持 GPU 显式指定；远程 shell 一律走 `colab ssh -s NAME -- <cmd>`（`colab exec` 在 Windows 曾挂起，不使用）；同一 runtime 同时只允许一条活动 SSH 连接，脚本内所有 SSH 调用串行，重试时用 `--force`；`colab upload` 可直接传 Windows 路径；`colab upload`（远端 `/tmp/cpr_*`、`/content/cpr/`）与 `colab download` 均可用。活动会话 `colab sessions` 行格式：`[name] gpu-t4-... | Hardware: T4 | Shape: Standard | Variant: GPU`。
- **验收汇总**：`ask --image` 反推输出干净单段英文 prompt（Samoyed 示例）；中文追问“把光线改成冷色调雨夜，其他保持不变”仅改光影为冷调雨夜、其余构图/主体保持；`idea --count 3 --save` 高温度下原生 JSON 一次解析成功（3 条中文短标题 + tags，写入 `drafts/2026-12-29.jsonl` ID 1–3）；`draft list/get/copy` 离线可用（`copy` 经 `Get-Clipboard` 校验 Unicode 内容一致）；`idea --from-draft 1 --count 2 --no-save` 输出 2 条不同方向变体。全部验证累计消耗约 0.39 CU（余额 191.04 → 190.65，T4 1.32 CU/hr；含两次 L4 容量等待、4 个 T4 会话与一次 `shutdown` 兜底导致的 IDLE 计费实验）。
- **偏差与残余限制**：(1) L4/A100 受 Colab 后端容量/成本限制未实跑，仅验证了 HF 动态选文件逻辑；T4 9B 为实际验证路径。(2) `ask` 对长边 <1024px 的图不强行放大。(3) 远端临时图/payload 保留到 `down` 统一清理（便于 SSH 重试复用同一 payload），`down` 已验证清理 `/tmp/cpr_*`。(4) 看门狗释放依赖 Colab VM 内 `TBE_RUNTIME_ADDR` 环境变量存在（External Colab 镜像均具备）；若未来镜像移除该变量，只能退回兜底逻辑并需人工 `down`。
