\# Project rules for the coding agent



\- skill/criteria.yaml is the single source of truth for every threshold,

&#x20; parameter, unit, page citation and feedback text. Never hardcode a number

&#x20; that appears there. Read it at runtime.

\- Do not edit anything in skill/ unless the task says so.

\- Do only the task in the current prompt. Do not build ahead.

\- Keep functions small, with a one-line docstring each.

\- Before adding a new dependency, name it and say why.

\- No secrets in code. Read keys from environment variables only.

\- Image coordinates: pixels, y increases downward.

\- Every measurement carries a type: measured or estimated.

\- When unsure about a requirement, stop and ask instead of guessing.

\- After each task, explain in plain language: what you built, the critical

&#x20; path through it, where each number comes from, and anything you assumed.
- Use the virtual environment in .venv. Install all packages there, never globally.

