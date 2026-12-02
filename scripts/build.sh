#!/bin/sh
# Build all commands (server, example, harness) into ./bin.
set -eu
cd "$(dirname "$0")/.."
go build -o bin/ ./cmd/...
echo "built: $(ls bin | tr '\n' ' ')"
