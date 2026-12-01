# ML-Architect Skill

End-to-end machine learning engineering playbook and deterministic audit toolkit for AI coding agents (**Antigravity**, **Claude Code**, **OpenCode**).

## What's Included

- **`SKILL.md`**: 7-gate leak-proof ML workflow covering problem framing, data hygiene & leakage firewalls, baseline ladder, regime-aware algorithm selection, leak-free feature engineering, error analysis / Optuna HPO / Caruana & stacking ensembles / calibration, and deep learning discipline.
- **`scripts/`**:
  - `audit_dataset.py` — Schema, missingness, skew, duplicates, timeline non-monotonicity detector, and contemporaneous rolling-rule / target-correlation leakage scanner.
  - `leakage_guard.py` — Train/test exact row/group/timestamp overlap detection + HistGradientBoosting Adversarial Validation.
  - `baseline_bench.py` — Leak-proof multi-fold CV leaderboard across `Dummy`, `Ridge`/`LogisticRegression`, `MLP`, `LightGBM`, `XGBoost`, and `CatBoost`.
- **`references/`**: Progressive-disclosure guides (`01-problem-and-metrics.md` through `06-deep-learning-best-practices.md`).
- **`evals/evals.json`**: Benchmark prompts & verifiable assertions.

## Install Globally

Clone this repository into your agent's global skills folder:

- **Antigravity**: `~/.gemini/config/skills/ml-architect`
- **Claude Code**: `~/.claude/skills/ml-architect`
- **OpenCode**: `~/.config/opencode/skills/ml-architect`
- **Universal `.agents`**: `~/.agents/skills/ml-architect`

```bash
git clone https://github.com/ShaikhWarsi/ML-Architect-Skill.git ~/.claude/skills/ml-architect
```
