#!/usr/bin/env bash
module load openssl/3.6.1-3bkk python/3.11.11
OPENSSL_LIB=/oscar/rt/9.6/25/spack/x86_64_v3/openssl-3.6.1-3bkkpopzwzn23gaey5xsmh7kjcposipt/lib64
export LD_LIBRARY_PATH="${OPENSSL_LIB}:${LD_LIBRARY_PATH}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"
python - <<'PY'
import ssl
print(f"SSL ok: {ssl.OPENSSL_VERSION}")
PY
