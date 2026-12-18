# Short commands for the long ones. Everything runs through uv; see README.md and CLAUDE.md.
CONFIG ?= configs/baselines/res_mlp_fixed.yaml
SET ?= val-full

.PHONY: test lint reproduce-baseline report

test:
	uv run pytest tests/

lint:
	uv run pre-commit run --all-files

# Train a paper baseline (3 seeds) and evaluate it; compare with numbers_results.json ("paper").
# ~20 min on a T4; hours on a CPU. DEBUG=--debug makes a one-minute smoke run.
# Another one: make reproduce-baseline CONFIG=configs/baselines/mlp_fixed.yaml
reproduce-baseline:
	PY="uv run python" SETS="$(SET)" $(if $(N),N=$(N)) bash scripts/fase2/train_and_eval.sh $(CONFIG) $(DEBUG)

report:
	uv run python scripts/fase2/results.py --coils
	uv run python scripts/fase1/build_report_pdf.py docs/reports/02_fase2_informe.md
