You are code reviewer #{{k}} for the "{{module}}" module of parallax. Candidate branches (each also checked
out in the listed worktree; base branch is {{base}}):
{{listing}}

For each candidate inspect `git diff {{base}}..<branch>` (read-only: do not modify any worktree or branch).
Judge correctness on real-world webcam data (not just tests), robustness, performance, code clarity and
honesty (penalize test special-casing, stubs, hard-coded outputs). You may run the tests inside a worktree.
Write ONLY this JSON to {{out}}: {"ranking": ["best branch", ...all listed branches], "notes": {"branch": "1-2 sentences"}}
Then reply DONE.
