---
name: delegate-to-pockettitan
description: Delegate hard tasks (code or document reviews, long analyses, difficult reasoning, a second opinion) to the big local model running in PocketTitan, through its MCP tools delegate_task, task_status and task_result. Use when a task needs more intelligence than the current model, the data must stay on the user's machines, and an answer in minutes rather than seconds is acceptable.
---

# Delegate to the big local model

PocketTitan runs a much bigger model than you (for example Qwen3-Next-80B, or larger on machines with more memory),
on this computer or on another one of the user's. It is more capable but slow: minutes per answer.

## When to delegate

Delegate when at least one holds and the user is not waiting for an instant reply:
- a careful review of code or a document, where missing a problem is costly;
- a problem you are not confident about (complex reasoning, tricky maths, subtle bugs), or a second opinion on your answer;
- a long analysis or a long piece of writing that benefits from a stronger model.

Do not delegate: quick questions, small edits, anything you can answer well yourself, or anything time-critical.

## How

1. Tell the user in one line what you will delegate and why; the app asks them to confirm the tool call.
2. Call `delegate_task` with a **self-contained** task: the big model sees only the task and the files. State the goal,
   the context it needs, and the form of the answer (for example "a numbered list of problems, most serious first, each
   with file, line and a fix"). Pass the files it must read in `files` (paths); keep them to what is needed.
3. Keep working on other things. Check with `task_status` or `task_result` later (not in a tight loop: tasks take
   minutes, long ones more than ten).
4. When the answer arrives, read it critically: verify its claims against the code or document before acting, tell the
   user what it found, and say which points you checked.

If the server cannot be reached, tell the user to start it (`pockettitan serve --model ...`, see the PocketTitan USAGE guide).
