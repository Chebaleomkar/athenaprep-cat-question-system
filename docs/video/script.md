# Showcase video: final script

90 seconds, 1920x1080, 30 fps. Two narrators: **M** (male) and **F** (female). All app footage is
recorded from the app running locally with Claude. The camera, cursor, click rings, step labels and
callouts are added on top.

| # | Time | Picture | Narrator and line |
|---|---|---|---|
| 1 | 0:00 | A real question. The answer lights up, then the other options. | **M** AI can write an exam question in seconds. But is the answer right? And is it the only one? |
| 2 | 0:06 | Into the app. | **M** AthenaPrep writes CAT-style practice questions, then makes every one of them prove itself. |
| 3 | 0:13 | Choose a section, topic and difficulty, then generate. 2.3x speed. | **F** Pick a section, and the topics follow. Choose one, set the difficulty, and generate. |
| 4 | 0:19 | The check steps appear. Sped up: the run took 2 min 28 s. | **F** Claude writes a draft. A program solves it without the answer key. Three blind solvers vote. Then it's checked for copies and difficulty. |
| 5 | 0:28 | Both attempts fail a check. The result is "Needs human review". | **F** Here, the first draft was too close to an existing question, so the app rewrote it. The second came out too easy. So it wasn't approved. It goes to a human. |
| 6 | 0:38 | Open "Answer and solution". | **F** Open the solution, and the working is there, step by step. |
| 7 | 0:42 | Browse: filter, pick Q01, then reveal the answer. 4x speed while filtering. | **F** A student opens Browse, filters, and picks a question. Work it out first. Then reveal the answer. You see every step, and the mistake behind each wrong option. |
| 8 | 0:52 | Q01's history: attempt 1 fails, attempt 2 passes. | **M** This one failed at first too. The evidence went back to the writer, and the second attempt passed every check. |
| 9 | 0:59 | The design document, the installed tools, then the full run. Replay of saved Claude responses, 8x speed, start-up cut. | **M** It began as a written design. It runs on Python, with a local search for similar questions. One command runs the whole set of twenty-four. |
| 10 | 1:09 | The Evaluation page. | **M** Fifteen passed first time. After rewrites, twenty-three. An AI expert review confirmed all twenty-four answer keys. Difficulty is still the weakest check. It flagged six of twelve good questions by mistake. |
| 11 | 1:24 | Q01 again, marked Approved. | **M** Don't just trust a question. Check it. |
| 12 | 1:26 | Links to the live app and the code. "Built with the help of AI coding agents". | **M** Try it, and see every check for yourself. |

## Sources

- Numbers: `outputs/metrics.json` (`benchmark`, `defects`, `expert_panel`).
- Q01 and its history: `outputs/questions.json` and `outputs/attempts.jsonl`.
- Shots 4 to 6 show one real live run. It ended in human review, and the video says so.

## Rules

- Every speed change and time cut has a label.
- Panel results are called "AI expert review".
- No local paths, names, emails or keys are shown. The end card links include public usernames.
- Sound and voice licences are in `credits.md`.
