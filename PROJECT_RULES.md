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

* Use the virtual environment in .venv. Install all packages there, never globally.
* \- At the end of each task, once I confirm the checks passed, run git add
* &#x20; and git commit with a short message naming the step. Show me git status
* &#x20; before committing. Never commit .venv, models, samples, outputs or .env.
* \- Do not write to BUILD\_LOG.md or TIME\_LOG.md unless I give you the exact
* &#x20; text to add.

