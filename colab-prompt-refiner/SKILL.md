---
name: colab-prompt-refiner
description: 当需要基于参考图反推或用中文多轮润色 ComfyUI（Flux/HunyuanVideo/Wan）英文自然语言提示词、无灵感批量生成/裂变提示词、查看离线灵感池、启停远端 Colab 视觉推理会话或开本机 WebUI 隧道时使用。通过 Colab CLI 在无头 llama-server 上运行 abliterated VLM，默认零网页操作（可选本机 127.0.0.1 WebUI）、不挂 Drive、不用公网穿透。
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
7. 用户想直接在浏览器里和远端 VLM 聊天/看 WebUI 时，在会话已 `up` 后运行 `webui`，把 stdout 打印的 `http://127.0.0.1:<port>` 给用户；用户说不用了/关机时 `webui --stop`（或直接 `down`，`down` 会自动先停隧道）。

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
python scripts/colab_vlm.py webui                      # 建立本机 SSH 转发隧道并打印 http://127.0.0.1:<port>
python scripts/colab_vlm.py webui --port 9944 --open  # 指定本机端口并自动打开浏览器
python scripts/colab_vlm.py webui --stop               # 停掉隧道并释放端口（等价：webui stop）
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
| `t4`（回退/保底） | ~15–16 GiB | `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | `Q4_K_M`（5.63 GB）+ `mmproj-BF16`（0.92 GB） |

T4 模型选择说明：原先用 `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF`（Huihui 的粗粒度 abliteration）；现改用 `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`（更强的 refusal 移除、下载/收藏量明显更高，自报 0/465 refusals）。两者同为 Qwen3.5-9B 底座、`qwen35` 架构、带视觉 mmproj，T4 Q4_K_M 显存占用一致，可直接替换。

`up` 先请求指定 GPU（默认 L4）：L4 失败/超时自动回退 T4 并在 stderr 说明；`--gpu a100` 失败不降级；实际档位以远端 `nvidia-smi` 型号为准（`nvidia-smi` 结果含 `L4`→l4、`A100`→a100、`T4`→t4）。`--no-vision` 跳过 mmproj，用纯文本模式启动（T4 纯 `idea` 更省更快，实测 5.63 GB 下载 + 加载约 113–116s）。

## 会话与费用纪律

- 只操作本 skill 的命名会话（默认 `vlm`，可用 `COLAB_VLM_SESSION` 覆盖）；不要停止用户其他会话。同名会话已存在时 `up` 复用该 VM（幂等重装/重启），已健康时直接返回 `VLM_UP_OK (already running)`。
- `up` 在远端同时启动空闲看门狗（默认每 60s 检查 `max(/tmp/last_activity, /content/cpr/llama-server.log mtime)`，1500s = 25 分钟无请求则释放 runtime）；每次 `ask`/`idea`（以及 `up` 就绪时）刷新 `/tmp/last_activity`，WebUI 聊天请求会追加 `llama-server.log` 从而刷新其 mtime（详见下方「看门狗联动」）。
- 调试/测试可覆盖环境变量：`COLAB_VLM_IDLE_TIMEOUT`（秒，默认 1500）、`COLAB_VLM_WATCHDOG_INTERVAL`（秒，默认 60）、`COLAB_VLM_NEW_TIMEOUT`（`colab new` 单次等待，默认 90s）、`COLAB_VLM_UP_TIMEOUT`（bootstrap 总超时，默认 2400s）、`COLAB_VLM_HEALTH_TIMEOUT`（/health 等待，默认 900s）。生产使用务必保持默认 25 分钟。
- 远端 `llama-server` 仅绑定 `127.0.0.1:9931`，不用 ngrok/cloudflared/gradio share，不挂 Google Drive。默认所有推理请求由 VM 内的 `/content/cpr/remote_bundle.py infer` 发起；`remote_bundle.py` 由 `up` 自动上传到 `/content/cpr/`。只有显式执行 `webui` 时才会建立本机回环 `ssh -L 127.0.0.1:<port>:127.0.0.1:9931`（经 `colab ssh --proxy-mode` 桥），它会占用唯一 ssh 槽，期间脚本的 `ask`/`idea`/`status` 自动改走本地转发口（见「本机 WebUI」）。
- 代理进程管理：`up` 通过 `colab ssh` 启动的远端 bootstrap、llama-server、watchdog 全部用 `start_new_session=True` + 忽略 SIGHUP 脱离 SSH 进程组；本地 `up` 轮询 `/content/cpr/up_status.json` 与日志尾部（进度写 stderr），不占用长连接。
- `down`：先停本地 `webui` 隧道（若在跑，含清理 `.runtime/webui.json`/`webui.log`），再经 `colab ssh` 杀 watchdog + llama-server、删除远端 `/tmp/cpr_*` 临时图/payload 和 `/content/cpr`（仅本 skill 文件），再 `colab stop -s <session>` 并复查 `colab sessions`，清本地 `.runtime/`，保留 `drafts/`。会话已被看门狗释放时 `down` 幂等清理本地状态（含残留 webui 记录）；停止失败则保留 `.runtime/` 并退出非 0。
- 费用参考：T4 1.32 CU/hr（实测 2m26s 会话约 0.05 CU，完整 cold `up`+一次视觉 `ask`+多轮+`idea` 约 0.17 CU）；L4 约 4–5 CU/hr；A100 更高。

## 本机 WebUI（`webui` 子命令）

方案：llama-server 自带 Llama Chat WebUI + 本机 OpenSSH 本地端口转发（仅绑 `127.0.0.1`）。用户在本机浏览器直接和远端 VLM 聊天，输入不经过 agent。

**用法**

```bash
python scripts/colab_vlm.py webui                 # 默认本机 9931；被占用则自动选空闲端口
python scripts/colab_vlm.py webui --port 9944     # 指定本机端口（被占用会报错退出）
python scripts/colab_vlm.py webui --open          # 就绪后自动打开默认浏览器
python scripts/colab_vlm.py webui --stop          # 停隧道并释放端口（等价 `webui stop`）
```

- 前提：`state.json` 存在且 `colab sessions` 里该会话仍活跃；否则报错提示先 `up`。
- 成功时 stdout 只打印本地 URL（如 `http://127.0.0.1:9931`），其余日志走 stderr。隧道进程后台常驻、命令立即返回；重复执行 `webui` 若隧道仍存活则复用并打印同一 URL（指定不同 `--port` 会报错提示先 stop）。
- 记录写在 `.runtime/webui.json`：`pid`（本地 ssh 进程）、`port`、`url`、`remote_port`、`session`、`started_at`、`started_at_iso`、`log`（`.runtime/webui.log`）。
- `status` 增加 `webui: running (pid ..., port ..., url ..., started_at ...)` 或 `webui: stopped` / `stopped (stale record, pid ...)`。
- `webui --stop` 杀掉本地 ssh 进程树、等待退出、删除 `.runtime/webui.json` 与 `.runtime/webui.log`；重复 stop 输出 `WEBUI_NOT_RUNNING`。

**实现要点**

- 本机命令：`ssh -N -L 127.0.0.1:<port>:127.0.0.1:9931 -o ProxyCommand="<colab> ssh --proxy-mode -s <session>" -o ExitOnForwardFailure=yes -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=<nul|/dev/null> -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes root@colab-runtime`。
  - `colab` CLI 0.8.1 的 `colab ssh` 没有 `-L` 参数；`--proxy-mode` 是 WebSocket-stdio 桥，由 OpenSSH 当 `ProxyCommand` 调用。目标主机用 CLI 内置的抽象名 `root@colab-runtime`；默认公钥顺序 `~/.ssh/id_ed25519` → `id_ecdsa`（与 `colab ssh` 发 `X-Colab-Ssh-Pubkey` 的顺序一致）。Windows 下 ProxyCommand 路径转正斜杠并引号包裹。
  - 脱离/存活：Windows 用 `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`，POSIX 用 `start_new_session=True`；stdout/stderr 重定向到 `.runtime/webui.log`。`--stop`/`down` 按 pid 杀进程树（Windows `taskkill /T /F`，POSIX `killpg`）并等待进程消失。
  - 仅绑定 `127.0.0.1`：`-L 127.0.0.1:<port>:...` 明确限定回环地址；实测 `Get-NetTCPConnection -LocalPort 9931 -State Listen` 仅 `127.0.0.1`（进程为 ssh 隧道），`netstat -ano` 同样只有 `127.0.0.1:9931 LISTENING`。
  - `webui` 就绪判定：轮询本地 `http://127.0.0.1:<port>/health` 直到 HTTP 200（最多 45s）；ssh 提前退出则读取 `webui.log` 尾部报错并清理记录。
- 本机 curl 注意：WebUI 静态资源是 gzip 的，必须带 `Accept-Encoding: gzip`（`curl --compressed`）；否则 GET `/` 返回 `HTTP 415 Error: gzip is not supported by this browser`。浏览器会自动带，不受影响。

**单 ssh 槽冲突（实测）与方案 A**

- 实测隧道活跃时 `colab ssh -s vlm -- true` → `[colab] Already-active SSH session (HTTP 429): another colab ssh is connected to this runtime...`，退出码 255。
- `colab ssh --force -s vlm -- ...` 会执行 `pkill -P $(pgrep -o -x sshd)`，把隧道对应的远端 sshd 会话一起杀掉：实测隧道立即断开（`webui.log` 出现 `client_loop: send disconnect: Unknown error`，本地 pid 退出、`/health` 000）。用 WebUI 期间不要跑 `--force`；需要 `down` 时脚本会先停隧道再 ssh。
- `colab sessions` / `colab usage` / `colab ls` / `colab download` 等 REST 操作不受 ssh 槽影响，隧道活跃时仍可用。
- 脚本采用 **方案 A**（隧道活跃时绕开 ssh）：
  - `ask`：直接 POST 本地 `http://127.0.0.1:<port>/v1/chat/completions`；`--image` 把本地压缩后的参考图 base64 内联进 `image_url` data URI，不再 `colab upload`、不再走 `remote_bundle.py infer`。
  - `idea`：同样直接 POST 本地转发口（`call_infer_tunnel`）。
  - `status`：隧道活跃时用本地转发口 `/health` 判活，并跳过 ssh 远端检查（打印 `remote_check: skipped ...`）；`colab sessions`/`usage` 仍走 REST。
  - `down`：先停本地隧道（并 `sleep 1` 让远端 sshd 释放槽），再走 ssh 清理与 `colab stop`；`ssh_json` 自带重试/`--force` 兜底可处理停隧道后数秒的 429 残留。
  - 实测隧道活跃时 `ask --image`、`idea`、`status` 全部成功，无 429；停止隧道后 `status` 恢复 ssh 远端检查（`health: HTTP 200`、`llama_server: alive`、`watchdog: alive`）。

**看门狗联动（实测）**

- 问题：WebUI 直接打 llama-server `/v1/chat/completions`，不经过 `remote_bundle.py infer`，不会刷新 `/tmp/last_activity`，用户聊天时会被 25 分钟空闲看门狗误关。
- 实测该版 llama-server（`1.2.0-dev build 13368`）默认（`verbosity=3`）每次请求都会往 `/content/cpr/llama-server.log` 追加 `slot print_timing` / `slot release` 等行，**文件 mtime 随每次请求更新**（实测 `stat -c %Y`：请求前 `1798513465` → 请求后 `1798513501`）。该 build 的 `--help` 没有 `--log-requests`（代码仍会在存在该 flag 的 build 上自动追加），`/metrics` 默认关闭（返回 501）。日志不含 prompt 文本，仅计时/槽位信息。
- 机制：远端 watchdog 每轮计算 `last = max(/tmp/last_activity, os.path.getmtime('/content/cpr/llama-server.log'))`，`idle = now - last`，达到 `COLAB_VLM_IDLE_TIMEOUT` 才释放 runtime。因此 `ask`/`idea` 刷新 `last_activity`，WebUI 请求刷新 log mtime，两者都算活动。
- 实测短超时 `COLAB_VLM_IDLE_TIMEOUT=90 COLAB_VLM_WATCHDOG_INTERVAL=15`（T4，T0=03:15:00 UTC 健康就绪；03:15:24 从本地转发口发一次 chat completion 返回 `alive`）：watchdog 日志 03:15:30 `idle=6s`（若只看 last_activity 应为 30s），随后 03:16:30 `idle=66s`、03:16:45 `idle=81s`，**越过 T0+90s 仍存活**（`colab sessions` 仍列出会话、本地 `/health` 200）；停手后约 03:17:00 空闲达 90s 触发 `/unassign`，03:17:35 复查 `colab sessions` 空、`colab usage` `0.00/hr` / `Active assignments: 0`，本地隧道随 VM 释放断开（`/health` 000）。
- 会话已被看门狗释放时 `.runtime/webui.json` 会残留为 stale 记录：`status` 显示 `webui: stopped (stale record, pid ...)`，`down` 会清掉本地记录并幂等收尾。

**WebUI 能力与图片支持（实测结论）**

- GET `http://127.0.0.1:<port>/`（带 `--compressed`）→ HTTP 200、`text/html; charset=utf-8`、1809 bytes（gzip 后；原始 HTML 14450 bytes），标题/注释为静态构建的 Llama Chat 前端；静态 JS/CSS 资源（`_app/immutable/...`）均 200。`/props` 显示 `modalities: {"vision": true, "video": true, "audio": false}`。
- 静态 JS（`_app/immutable/chunks/CRwSs5sh.js`）包含 `image_url`、`input_video`、`PDF_AS_IMAGE`、`MAX_IMAGE_RESOLUTION`、附件类型与 base64 data 处理，前端支持图片/PDF/视频附件。
- 实测经本地转发口发送多模态 `POST /v1/chat/completions`（`image_url` data URI 内联一张 320×240 JPEG：白底红圆 + 蓝方块）→ HTTP 200，1.67s，回答 `A red circle and a blue square.`（`prompt_tokens=109`）。
- 实测流式 SSE `"stream": true` 经转发口正常分块：HTTP 200，1.63s，12 个 `data:` 行 + `data: [DONE]`，`delta.content` 依次为 `1`、空格、`2`…`5`。
- 结论：该 build 内置 WebUI 支持图片附件与视觉多模态；CLI `ask --image` 仍可用（隧道活跃时走本地内联 data URI）。

**与 `down` 的关系**

- `down` 首先调用 `stop_webui_tunnel()`：杀掉本地 ssh 隧道、删除 `.runtime/webui.json` 与 `webui.log`，随后再走原有远端清理 + `colab stop` + 清空 `.runtime/`（保留 `drafts/`）。
- `webui --stop` 只停本地隧道、不动远端会话；停止后 ssh 槽有数秒释放延迟，之后 `status`/`ask`/`idea`/`down` 的 ssh 路径恢复可用。

## 离线灵感池

- 落盘：`drafts/YYYY-MM-DD.jsonl`，每行 `{id, title_zh, tags, prompt, created_at}`，ID 跨所有 `*.jsonl` 全局递增。
- `draft list|get <ID>|copy <ID>` 完全离线，不连 Colab；`get` 只输出英文 Prompt；`copy` 用系统剪贴板（Windows 用 ctypes `CF_UNICODETEXT` 支持 Unicode，回退 `clip`；macOS `pbcopy`；Linux `wl-copy`/`xclip`/`xsel`）。
- `.gitignore` 已忽略 `drafts/`、`.runtime/`、`__pycache__/`、`*.pyc`，状态与草稿不会入库。

## 合规底线

- 仅用于合法成人向/艺术创意内容与虚构或 AI 生成的参考图。
- **严禁**用于违法内容（尤其是 CSAM）或未经授权的真人换脸 / deepfake（Colab 明令禁止 deepfake）。
- 不将参考图、提示词、日志写入云盘或第三方服务；参考图只经 `colab upload` 临时放在自己会话的 `/tmp/`，`down` 时清除；远端不启用任何公网隧道。
- `webui` 的 SSH 转发仅绑定本机 `127.0.0.1`，只供本机浏览器访问；**不要把端口改成 `0.0.0.0` 或转发到局域网/公网**（llama-server 默认无 API key 且 CORS 允许所有来源）。这绕开的是 agent 转发路径，不改变 Google Colab 条款；仍严禁挂载 Drive 与任何公网穿透（ngrok/cloudflared/gradio share 等）。

## 实测踩坑与运行记录（2026-12-29 真机验收）

- **L4 容量**：本机账号当日两次 `colab new --gpu L4` 均被 Colab 后端以 `HTTP 503 while allocating L4` 拒绝（约 196s 后返回）；默认 90s 等待会先超时然后自动回退 T4。L4/A100 的 HF 文件名已用 `list_repo_files` 实测动态匹配到（见上表），但受后端 L4 容量限制未能在 L4 上执行模型；完整真机流程在 **Tesla T4** 上验证通过。若 L4 有容量，`up --gpu l4` 即按上表 27B 路径执行（下载量约 17.5 GB，预计数分钟）。
- **llamaup 安装**：`curl -fsSL https://raw.githubusercontent.com/keypaa/llamaup/main/install.sh | bash -s -- --no-rc` 在 T4 上成功，下载 `llama-v1.2.0-linux-cuda12.4-sm75-x64.tar.gz`（约 1.2 GB）并校验 SHA256，安装到 `/root/.local/bin/llama-latest-sm75/`（wrapper `/root/.local/bin/llama-server`，稳定软链 `/root/.local/bin/llama-current`）；`llama-server --version` = `version: 1.2.0-dev (build 13368, commit 7b923e60a)`。
- **启动参数**：`llama-server -m <model> --mmproj <mmproj> --host 127.0.0.1 --port 9931 -ngl 99 -c 8192 --jinja --reasoning-budget 0`。`--reasoning-budget` 是按 `--help` 动态探测后加入的（旧版无此 flag 会自动省略）。启动日志确认 `loaded multimodal model ... mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf`、`listening on http://127.0.0.1:9931`；`nvidia-smi` 显示 `Tesla T4, 6637 MiB / 15360 MiB`（9B Q4 + mmproj + 8K 上下文全量 GPU offload）。日志默认 verbosity 不打印逐层 offload 行，GPU 生效以 `-ngl 99` 进程 cmdline + `nvidia-smi` 显存占用为证据。
- **跨进程存活**：`up` 返回后另起独立 `colab ssh -s vlm -- curl http://127.0.0.1:9931/health` 返回 `{"status":"ok"}` / `HTTP_CODE=200`，llama-server PID 与看门狗在独立 SSH 调用后仍存活。
- **thinking 关闭**：请求体带 `chat_template_kwargs: {"enable_thinking": false}`，服务端 `--reasoning-budget 0`；实测全部 `ask`/`idea` 响应 `reasoning_len=0`、`finish_reason=stop`。脚本另外对返回文本剥除 thinking 块和 `<|...|>` 特殊标记、Markdown 围栏、包覆引号和常见前缀，双保险。
- **耗时实测（Tesla T4，cold bootstrap）**：`colab new` T4 5–6s，SSH ready 5–14s，远端 `up` 总耗时 131–139s（Vision 含 mmproj；其中 llamaup 安装 36–66s、5.63 GB + 0.92 GB 下载约 27–40s（HF CDN 波动）、模型加载 30s）；`--no-vision` 119–122s。视觉 `ask`（1546×1213 → 346 KB JPEG，约 2000 prompt tokens）推理 15.9s / 墙钟 19.5s；纯文本追问 12.2s / 12.4s；`idea --count 3` 16.3s / 23.5s；`idea --from-draft 1 --count 2` 13.6s / 20.5s；`idea --count 1 --no-vision` 6.4s。
- **看门狗释放的真实机制（重要）**：SSH 非交互进程不继承内核环境变量 `TBE_RUNTIME_ADDR`，直接 `from google.colab import runtime; runtime.unassign()` 会因找不到运行时管理服务而失败；此时若退而 `shutdown -h now` 把 VM 停掉，Colab 会话会卡在 `Status: IDLE` 且 `Active assignments: 1` 继续按 1.32 CU/hr 计费（实测确认）。正确做法：从 `/proc/1/environ`（或任意进程 environ）读出 `TBE_RUNTIME_ADDR`（实测 `172.28.0.1:8011`），由独立进程 `POST http://<addr>/unassign`。实测 `COLAB_VLM_IDLE_TIMEOUT=90` / `COLAB_VLM_WATCHDOG_INTERVAL=15`：`idle=93s` 触发 `IDLE_TIMEOUT_REACHED` → `POST http://172.28.0.1:8011/unassign -> status=200` → `colab sessions` 立即清空（`Pruned 1 stale local session(s)`，`No active sessions found on server`），`colab usage` 变为 `Usage rate: 0.00/hr` / `Active assignments: 0`。脚本保留 `/unassign` 失败后的兜底（含 `shutdown`），但正常路径不应走到兜底。测试后代码默认值已恢复为 1500s / 60s。
- **CLI 差异与注意**：`colab` 0.8.1 无 `--version`；`colab new -s NAME --gpu L4|T4|A100` 支持 GPU 显式指定；远程 shell 一律走 `colab ssh -s NAME -- <cmd>`（`colab exec` 在 Windows 曾挂起，不使用）；同一 runtime 同时只允许一条活动 SSH 连接，脚本内所有 SSH 调用串行，重试时用 `--force`；`colab upload` 可直接传 Windows 路径；`colab upload`（远端 `/tmp/cpr_*`、`/content/cpr/`）与 `colab download` 均可用。活动会话 `colab sessions` 行格式：`[name] gpu-t4-... | Hardware: T4 | Shape: Standard | Variant: GPU`。
- **WebUI 隧道（`webui` 子命令）实测（T4，2026-12-29）**：
  - `webui` 启动：`ssh -N -L 127.0.0.1:9931:127.0.0.1:9931 -o ProxyCommand="C:/Users/ptlan/.local/bin/colab.exe ssh --proxy-mode -s vlm" ... root@colab-runtime`，约 10s 就绪，stdout 只输出 `http://127.0.0.1:9931`，ssh pid 后台常驻；`Get-NetTCPConnection -LocalPort 9931 -State Listen` 仅 `127.0.0.1:9931`（`netstat -ano` 同样只有 `127.0.0.1:9931 LISTENING`）。
  - `GET /` 带 `Accept-Encoding: gzip`（`curl --compressed`）→ HTTP 200 HTML（gzip 1809 B / 解压 14450 B），静态 JS/CSS 资源均 200；不带 gzip → HTTP 415 `Error: gzip is not supported by this browser`。`/props` 显示 `modalities: {"vision": true, "video": true, "audio": false}`；JS（`CRwSs5sh.js`）含 `image_url`、`input_video`、`PDF_AS_IMAGE`、`MAX_IMAGE_RESOLUTION` 等附件逻辑。
  - 经转发口多模态 chat（`image_url` 内联红圆+蓝方块 JPEG）→ HTTP 200，1.67s，回答 `A red circle and a blue square.`（`prompt_tokens=109`）；SSE `"stream": true` → HTTP 200，1.63s，12 个 `data:` 行 + `[DONE]`，逐 token 输出 `1`…`5`。
  - 单 ssh 槽：隧道活跃时 `colab ssh -s vlm -- true` → `[colab] Already-active SSH session (HTTP 429)` rc=255；`colab ssh --force -s vlm -- ...` 会杀掉远端 sshd 导致隧道立即断开（`webui.log`: `client_loop: send disconnect: Unknown error`，pid 退出、本地 `/health` 000）；`colab sessions`/`usage`/`ls`/`download`（REST）不受影响。
  - 方案 A 实测（隧道活跃）：`status` 输出 `webui: running (pid ..., port 9931, url http://127.0.0.1:9931, started_at ...)`、`health: HTTP 200 (via local webui tunnel)`、`remote_check: skipped`；`ask --image`（本地内联 5 KB JPEG，2.1s，输出干净英文 prompt）；`idea --count 2 --theme 雨夜霓虹 --no-save`（14.7s）；`idea --count 1 --save`（写入 `drafts/2026-12-29.jsonl` ID 1）；`up` 复用输出 `VLM_UP_OK (already running)`；均成功无 429。
  - 端口/生命周期：9931 被占用时自动选空闲端口（实测 61763）；`--port 9944` 生效；`--port` 被占或与运行中隧道端口不同会报错退出；重复 `webui` 复用现有隧道；`webui --stop`（及 `webui stop`）后 pid 退出、端口无 LISTENING、`.runtime/webui.json`/`webui.log` 删除，再次 stop 输出 `WEBUI_NOT_RUNNING`；停止后 `status` 恢复 ssh 远端检查（`health: HTTP 200`、`llama_server: alive`、`watchdog: alive`）。
  - 看门狗联动：`llama-server.log` mtime 请求前 `1798513465` → 请求后 `1798513501`；90s/15s 实测见上（03:15:30 `idle=6s`、03:16:30 `idle=66s`、03:16:45 `idle=81s` 越过 T0+90s 仍存活；停手后 ~03:17:00 自动 `/unassign`，03:17:35 `colab sessions` 空、usage `0.00/hr` / `Active assignments: 0`，隧道随 VM 释放断开）。会话被看门狗释放后 `webui.json` 为 stale，`status` 显示 `webui: stopped (stale record, pid ...)`，`down` 清理本地状态（cu_spent 0.03）。
  - `down`（隧道活跃，会话 45s）：先停本地隧道（pid 16240），远端 cleanup killed `[2125, 2126]`（llama-server+watchdog）、removed 1（`/content/cpr`），`colab stop` 后 `colab sessions` 空，usage `1.32/hr Active 1` → `0.00/hr Active 0`，余额 190.44（cu_spent 0.01），`.runtime/` 删除、`drafts/2026-12-29.jsonl` 保留且 `draft list` 正常；隧道 pid 已死、9931 无监听。
  - Windows 进程存活检测踩坑：`os.kill(pid, 0)` 在 Windows 上会调用 `TerminateProcess`，不能用来探活；改用 ctypes `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)` + `GetExitCodeProcess`。
- **T4 模型切换实测（2026-12-29，HauhauCS）**：`MODEL_SPECS["t4"]` 由 `mradermacher/Huihui-Qwen3.5-9B-abliterated-GGUF` 切换到 `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive`。`up --gpu t4` 2m52s 完成（bootstrap 121s；下载 `Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` 5.63 GB + `mmproj-...-BF16.gguf` 0.92 GB）；`state.json` 记录 repo/quant/vision 正确；`ask --image` 8.6s 正确描述测试图（红圆 + 蓝方块）；第二轮成人时尚摄影提示词 14.9s 正常输出（`finish=stop, reasoning_len=0`，无拒答/说教）；`idea --count 2 --no-save` 14.8s 正常输出 2 条 JSON；`webui` 隧道下 `GET /` 200（gzip 1809 B / 解压 14450 B）、`/props` `modalities.vision=true`、多模态 POST 1.84s 返回 `The image features a red circle and a blue square.`、SSE `"stream": true` 1.09s 返回 12 个 `data:` 行 + `[DONE]`（`1 2 3 4 5`）；`status` 显示 `webui: running` 且仅监听 `127.0.0.1:9931`；`webui --stop` 后端口释放；`down` 清理远端/会话（`cu_spent 0.05 CU`，余额 190.44 → 190.39），`colab sessions` 空、`.runtime/` 清空、`drafts/` 保留。
- **验收汇总**：`ask --image` 反推输出干净单段英文 prompt（Samoyed 示例）；中文追问“把光线改成冷色调雨夜，其他保持不变”仅改光影为冷调雨夜、其余构图/主体保持；`idea --count 3 --save` 高温度下原生 JSON 一次解析成功（3 条中文短标题 + tags，写入 `drafts/2026-12-29.jsonl` ID 1–3）；`draft list/get/copy` 离线可用（`copy` 经 `Get-Clipboard` 校验 Unicode 内容一致）；`idea --from-draft 1 --count 2 --no-save` 输出 2 条不同方向变体。全部验证累计消耗约 0.39 CU（余额 191.04 → 190.65，T4 1.32 CU/hr；含两次 L4 容量等待、4 个 T4 会话与一次 `shutdown` 兜底导致的 IDLE 计费实验）。WebUI 轮验收又消耗约 0.21 CU（余额 190.65 → 190.44；3 个 T4 会话：7m43s 含 L4 回退 0.17 CU、90s/15s 看门狗测试 0.03 CU、`down` 测试 0.01 CU），结束时 `colab sessions` 为空、`colab usage` 0.00/hr / Active 0。随后 T4 切换 HauhauCS 真机验收再消耗 0.05 CU（余额 190.44 → 190.39，会话 2m01s），结束时同样 `colab sessions` 为空、`colab usage` 0.00/hr / Active 0。
- **偏差与残余限制**：(1) L4/A100 受 Colab 后端容量/成本限制未实跑，仅验证了 HF 动态选文件逻辑；T4 9B 为实际验证路径。(2) `ask` 对长边 <1024px 的图不强行放大。(3) 远端临时图/payload 保留到 `down` 统一清理（便于 SSH 重试复用同一 payload），`down` 已验证清理 `/tmp/cpr_*`。(4) 看门狗释放依赖 Colab VM 内 `TBE_RUNTIME_ADDR` 环境变量存在（External Colab 镜像均具备）；若未来镜像移除该变量，只能退回兜底逻辑并需人工 `down`。(5) `webui` 依赖 `colab ssh --proxy-mode` 与 OpenSSH `ssh`；私钥若有 passphrase 且未进 ssh-agent，后台隧道无法交互输入口令会启动失败；`webui` 按 `~/.ssh/id_ed25519` → `id_ecdsa` 默认顺序选 key，暂不支持自定义 `--identity`。(6) 隧道活跃时唯一 ssh 槽被占：直接 `colab ssh` 会 429，`--force` 会杀断隧道；脚本的 `ask`/`idea`/`status` 已走方案 A 本地转发，`down` 自动先停隧道；停隧道后远端 sshd 释放槽有数秒延迟（脚本 `ssh_json` 重试/`--force` 兜底）。(7) WebUI 静态资源要求客户端 gzip（curl 需 `--compressed`），浏览器正常。(8) 看门狗联动依赖 llama-server 默认日志每次请求更新 `llama-server.log` mtime；若未来 build 静默且无 `--log-requests` flag，需改用 `/metrics` 或 `/slots` 轮询。(9) 真机仅验证 Windows 本机 + T4；macOS/Linux 使用标准 `ssh` + `start_new_session`/`killpg`，未实机验证。
