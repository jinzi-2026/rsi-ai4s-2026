# Lean 4.36.0 / Mathlib v4.36.0 Static Pitfalls & Workflow Skill

> Static reference text for the `lean_prover` competition agent (zero external model/library/proof-bank).

## 1. Environment & Forbidden Rules
- Header already loaded: `import Mathlib`, `set_option maxHeartbeats 400000`, `open Real Nat Finset BigOperators`.
- Only write the tactic block AFTER `:= by`. Do NOT repeat the theorem statement.
- NEVER use: `sorry`, `admit`, `native_decide`, `axiom`, `unsafe`, `implemented_by`, `extern`, `opaque`, `run_tac`, `elab`, `macro`, `syntax`, `#eval`, `decide!`.
- NEVER include rejected characters in your proof text: `"`, `` ` ``, `«`, `»`, `/--`, `/-!`.
- Allowed axioms only: `propext`, `Classical.choice`, `Quot.sound`.

## 2. High-Frequency Mathlib v4.36.0 Lemma Renames (from empirical compile audit)
When writing inequalities over ordered fields (`ℝ`, `ℚ`), prefer the `₀` variants:
- `div_le_div_iff` → **`div_le_div_iff₀`**
- `le_div_iff` → **`le_div_iff₀`**
- `div_le_iff` → **`div_le_iff₀`**
- `div_lt_iff` → **`div_lt_iff₀`**
- `lt_div_iff` → **`lt_div_iff₀`**

Also: `Topology` and `Rat` are NOT opened by default. Use `Set`/`Real`/`Nat`/`Finset` directly or write explicit namespaces when needed.

## 3. Avoiding `maxHeartbeats (400000)` Timeouts
- Avoid giant `nlinarith` / `decide` / `simp` calls on complex goals.
- Break proofs into short `have` lemmas; simplify each subgoal with `ring`, `field_simp`, `linarith`, `positivity`, or `norm_num`.
- If a tactic fails with `deterministic timeout at whnf`, decompose the goal instead of repeating the same call.

## 4. 30-Call Tool Budget Discipline
1. Start with a direct proof attempt OR a clean `have` skeleton using `sorry` placeholders in `lean_check(proof)`.
2. Read `messages` (line/column relative to your proof) and `goals` carefully before editing.
3. Use `lean_query(code)` (e.g. `#check div_le_div_iff₀`, `example ... := by exact?`) only when unsure of an exact lemma name or signature.
4. Keep each proof clean and concise to stay well under the 128K context window.
5. Call `submit(proof)` ONLY after `lean_check` returns `"status": "proved"` (no `sorry`, only allowed axioms). If budget runs out, submit your cleanest complete attempt.
