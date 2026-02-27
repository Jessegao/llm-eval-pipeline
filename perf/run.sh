# Baseline — mixed prompts, concurrency 1
python perf/load_test.py --concurrency 1 --prompt-type mixed

# Higher concurrency
python perf/load_test.py --concurrency 4 --prompt-type mixed

# Cache disabled
python perf/load_test.py --concurrency 1 --no-cache --prompt-type mixed

# With stop sequences
python perf/load_test.py --concurrency 1 --prompt-type mixed --stop $'\n' "Question:"

# Short vs long in isolation
python perf/load_test.py --concurrency 1 --prompt-type short
python perf/load_test.py --concurrency 1 --prompt-type long