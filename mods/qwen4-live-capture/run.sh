#!/bin/bash
# Verify the SHA-256 of every file in patches/, then apply the live-capture patch.
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches/apply.sh"