MODEL ?= llama3.2:3b

.PHONY: serve client eval perf help

help:
	@echo "Usage:"
	@echo "  make serve          - Start the ollama inference server"
	@echo "  make client         - Run sample prompt generations"
	@echo "  make eval           - Run benchmark evaluation"
	@echo "  make perf           - Run load/performance tests"

serve:
	python serve/serve.py --model $(MODEL)

client:
	python serve/client.py --model $(MODEL)