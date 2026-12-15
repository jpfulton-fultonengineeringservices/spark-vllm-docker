#!/bin/bash
# Verify the SHA-256 of every file in patches/, then apply the capture-allowlist patch.
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches/apply.sh"