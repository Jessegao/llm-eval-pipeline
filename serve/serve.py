#!/usr/bin/env python3
"""
serve.py - Start the ollama inference server.
Usage: python serve.py [--model llama3.2:3b]
"""

import subprocess
import argparse
import sys
import time
import requests

DEFAULT_MODEL = "llama3.2:3b"
OLLAMA_BASE_URL = "http://localhost:11434"


def wait_for_server(timeout: int = 30) -> bool:
    """Poll until ollama server is up or timeout."""
    print("Waiting for ollama server to start...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
            if r.status_code == 200:
                print(" ready!")
                return True
        except requests.exceptions.ConnectionError:
            pass
        print(".", end="", flush=True)
        time.sleep(1)
    print(" timed out.")
    return False


def ensure_model_pulled(model: str):
    """Pull the model if it isn't already available locally."""
    r = requests.get(f"{OLLAMA_BASE_URL}/api/tags")
    available = [m["name"] for m in r.json().get("models", [])]
    # Normalize: ollama may store "llama3.2:3b" or "llama3.2:3b-..."
    if not any(model in a for a in available):
        print(f"Model '{model}' not found locally. Pulling...")
        subprocess.run(["ollama", "pull", model], check=True)
    else:
        print(f"Model '{model}' already available.")


def main():
    parser = argparse.ArgumentParser(description="Start ollama inference server")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model to serve")
    args = parser.parse_args()

    print(f"Starting ollama server with model: {args.model}")
    print(f"Endpoint: {OLLAMA_BASE_URL}")

    # Start ollama serve as a background process
    server = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if not wait_for_server():
        print("ERROR: Server failed to start.")
        server.terminate()
        sys.exit(1)

    ensure_model_pulled(args.model)

    print(f"\nServer is live. Model '{args.model}' is ready.")
    print(f"  API base: {OLLAMA_BASE_URL}")
    print(f"  Press Ctrl+C to stop.\n")

    try:
        server.wait()
    except KeyboardInterrupt:
        print("\nShutting down ollama server...")
        server.terminate()


if __name__ == "__main__":
    main()