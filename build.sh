#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

mkdir -p dist
go test ./...
go vet ./...
go test -race ./...
go build -trimpath -o dist/argentum .
printf 'Argentum compilado en %s\n' "$ROOT_DIR/dist/argentum"
