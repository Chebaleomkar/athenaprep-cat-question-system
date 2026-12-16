---
title: AthenaPrep question generator
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
python_version: "3.12"
---

# AthenaPrep question generator

This demo shows 24 CAT-style practice questions that an AI system wrote and checked in four stages.

- **Browse** shows each question. Work it out, then reveal the answer, the solution and what each check found.
- **Evaluation** shows how well the checks performed.

The questions were written and checked by Claude models. No human has checked them. Do not use them in an exam without an expert review.

This hosted version shows saved results and makes no model calls. To generate new questions, run the project locally. Set `DEMO_SAVED_ONLY=1` in the Space settings.
