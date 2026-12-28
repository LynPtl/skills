# skills

pt / LynPtl 的 agent skills 仓库。每个 skill 占一个目录：

```
<skill-name>/SKILL.md
```

## 已有 skills

- [colab-comfyui](colab-comfyui/SKILL.md) — 用 Colab CLI 在 Google Colab GPU 会话里跑 ComfyUI，并通过 HTTP API 生图（安装、模型下载、API 格式 workflow、取回输出）。
- [pt-article-writing](pt-article-writing/SKILL.md) — 帮 owner 写/改长文（访谈找角度、收集具体素材、按 owner 口吻起草、收紧）。

## 使用

- Orca bot `pt`：`~/.orca/bots/pt/skills` 就是本仓库的工作副本。
- 其他端：clone 后把仓库根目录加为 skills 来源即可（如 omp 的 `skills.customDirectories`，或 symlink 到 `~/.claude/skills`）。
