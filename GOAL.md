<goal>
Run a bounded autonomous improvement pass for the Arena Fighters repo. Research
the current checkout, update the ranked improvement backlog
(`docs/autonomous_improvement_backlog.md`), implement one to three high-value
changes, verify them, and leave the next recommended slice for the following run.
</goal>

<constraints>
Keep each run finite and reviewable. Prefer one well-verified improvement over
many shallow edits.

Do not rewrite the environment, model architecture, or reward system without
first adding focused regression coverage and cheap evaluation evidence.
</constraints>

<output_contract>
Final response: the selected slice and why it ranked highest, verification
results, residual risks, and the next recommended slice.
</output_contract>
