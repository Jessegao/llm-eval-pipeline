# Full check — determinism + validation
python guardrails/validate.py

# Just determinism
python guardrails/validate.py --check determinism --repeats 3

# Test what happens at temperature=0.7 (nondeterminism visible)
python guardrails/validate.py --check determinism --temperature 0.7

# Just output validation
python guardrails/validate.py --check validation