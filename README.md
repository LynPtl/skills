# skills

pt / LynPtl 的 agent skills 仓库。每个 skill 占一个独立目录，遵循渐进式文档结构（精简 `SKILL.md` + 按需加载的 `references/` + 跨平台无外部依赖的 `scripts/`）：

```text
<skill-name>/
├── SKILL.md
├── references/   # 可选：底层原理、调优参数与排障说明
├── assets/       # 可选：提示词模板与配置素材
├── scripts/      # 本地与远端脚本（本地仅依赖 Python 3 标准库）
└── tests/        # 可选：本地单元测试
```

## 已有 skills

- [colab-comfyui](colab-comfyui/SKILL.md) — 通过 Colab CLI 在 Google Colab GPU 上无头运行 ComfyUI 并调用 HTTP API 生图：支持 HF / Civitai 模型与 LoRA 下载、SDXL / Flux / Krea / MOSS API workflow、参数网格 sweep、recipe 管理、CU 计费与 TTL 自动关机，支持 `HF_TOKEN` 与 `CIVITAI_API_KEY` 安全透传。
- [colab-prompt-refiner](colab-prompt-refiner/SKILL.md) — 通过 Colab CLI 在 Google Colab GPU 上无头运行 abliterated VLM（`llama-server`），用于参考图反推、中文多轮润色 ComfyUI（Flux / HunyuanVideo / Wan）英文自然语言提示词、掷骰批量吐词与裂变、离线灵感池管理，并支持仅绑定 `127.0.0.1` 的本机 WebUI 隧道、25 分钟远端空闲看门狗与 `HF_TOKEN` 安全透传（不挂 Drive、不开公网穿透；架构与隧道细节见 [references/internals.md](colab-prompt-refiner/references/internals.md)）。

## 通用前置准备（Colab 类 skill）

1. **`colab` CLI**：`uv tool install google-colab-cli`（或 `pip install google-colab-cli`），首次运行 `colab sessions` 完成浏览器 OAuth 登录。
2. **OpenSSH 与密钥**：确保 `ssh` 在 `PATH` 中，且存在 `~/.ssh/id_ed25519` 与 `~/.ssh/id_ed25519.pub`（或 `id_ecdsa`）。
3. **Python 3**：本地脚本仅用标准库（`colab-prompt-refiner` 本地压缩参考图可选安装 `Pillow`）。
4. **推荐配置 `HF_TOKEN`**（可选，但建议）：在 [Hugging Face Tokens](https://huggingface.co/settings/tokens/) 创建 **Read** token 并写入本机环境变量，避免拉取多 GB 模型时触发匿名 `429` 限流并支持 gated 仓库；`colab-comfyui` 如需 Civitai 受限模型/LoRA 另配置 `CIVITAI_API_KEY`。所有密钥仅通过本机环境变量注入，严禁提交到仓库。

## 使用

- Orca bot `pt`：`~/.orca/bots/pt/skills` 即为本仓库工作副本。
- 其他端：clone 后把仓库根目录加为 skills 来源即可（如 omp 的 `skills.customDirectories`，或 symlink 到 `~/.claude/skills`）。
- 个人数据（`recipes`、`outputs`、`drafts/`、`.runtime/` 与密钥）不入库；各 skill 均内置本地单元测试（`python -m unittest discover -s <skill>/tests`）。
