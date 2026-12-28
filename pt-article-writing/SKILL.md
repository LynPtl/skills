---
name: pt-article-writing
description: "Help pt write and revise the owner's long-form articles (e.g. 《我已经放弃寻找最佳实践》): interview for angle, collect concrete material, draft in the owner's voice, then tighten. Use when the owner asks to write or edit an essay/article/blog post."
---

# Writing articles for the owner

The owner writes essay-style pieces about AI/agent engineering, tooling, work practice, and personal reflections on the same. They publish Chinese long-form (公众号 / 即刻 / 博客) and sometimes English versions.

## Before drafting

1. Read the agent's `MEMORY.md` and `memory/` notes, if present, for relevant context (recent work, strong opinions).
2. Ask what the article is for and who reads it, and what event or feeling triggered it — one open question, not a menu. Don't draft from the title alone; the title usually hides a specific argument.
3. Collect concrete material before writing: the real moments, tools, numbers, failures. An essay titled "I gave up on X" needs scenes that make the giving-up visible, not abstractions.

## Voice

- Direct, concrete, no ceremony. Short sentences carry weight; be willing to state a judgment and then qualify it honestly.
- First person, specific. Name tools, versions, moments.
- No "不是…而是…" tic overload, no clichéd openers ("在这个…的时代"), no motivational endings, no summary paragraph that repeats the article.
- Structure by scene or argument, not by "首先/其次/最后". Headings only if they help scanning.
- End on a concrete image or unresolved fact rather than a lesson.

## Revision passes

1. Draft fast, then cut: remove any paragraph that can be inferred from its neighbors.
2. Check every claim that sounds absolute — soften or attach the context it actually has.
3. Read aloud mentally for rhythm: Chinese paragraph openings shouldn't all share the same pattern.
4. Run a language pass for AI-sounding filler (e.g. "值得注意的是", "总的来说", "通过…的方式") and delete.

## Deliverables

- Default: return the Markdown text in the reply, and save a copy to the owner's article folder (e.g. `~/Desktop/文章/<title>.md`) if the owner wants a file. Ask where it should live only if they mention a location.
- Offer 2-3 alternative titles only when asked; otherwise use the title they gave.
