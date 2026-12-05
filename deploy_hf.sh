#!/usr/bin/env bash
set -euo pipefail

HF_USER="ashim-1"
SPACE_NAME="${1:-smartstock-ai}"
SPACE_URL="https://huggingface.co/spaces/${HF_USER}/${SPACE_NAME}"
LIVE_URL="https://${HF_USER}-${SPACE_NAME}.hf.space"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="$(mktemp -d "/tmp/hf_space_${SPACE_NAME}_XXXXXX")"

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "=========================================="
echo "Deploying to Hugging Face Space:"
echo "  Space : ${SPACE_URL}"
echo "  Live  : ${LIVE_URL}"
echo "=========================================="
echo ""
echo "Make sure you already created the Blank Docker Space at:"
echo "  https://huggingface.co/new-space"
echo "  Owner: ${HF_USER} | Name: ${SPACE_NAME} | SDK: Docker -> Blank | Visibility: Public"
echo ""
echo "If prompted for Password, paste your Hugging Face WRITE token"
echo "(from https://huggingface.co/settings/tokens)."
echo ""

git clone "$SPACE_URL" "$TMP_DIR"

# Copy app files while preserving Hugging Face's README.md (which holds sdk: docker)
cp "${SRC_DIR}/Dockerfile" \
   "${SRC_DIR}/api.py" \
   "${SRC_DIR}/forecast.py" \
   "${SRC_DIR}/inventory.py" \
   "${SRC_DIR}/app.py" \
   "${SRC_DIR}/requirements.txt" \
   "$TMP_DIR/"

rm -rf "${TMP_DIR}/frontend" "${TMP_DIR}/models" "${TMP_DIR}/data"
cp -r "${SRC_DIR}/frontend" "${TMP_DIR}/frontend"
cp -r "${SRC_DIR}/models" "${TMP_DIR}/models"
mkdir -p "${TMP_DIR}/data"
cp "${SRC_DIR}/data/featured_data_deploy.csv" "${TMP_DIR}/data/"

# Ensure README.md has Hugging Face Space Docker metadata if empty/missing
if [ ! -f "${TMP_DIR}/README.md" ] || ! grep -q "^sdk: docker" "${TMP_DIR}/README.md"; then
  cat > "${TMP_DIR}/README.md" <<EOF
---
title: SmartStock AI
emoji: 📦
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
---
EOF
fi

cd "$TMP_DIR"
git add .
if git diff --cached --quiet; then
  echo "No changes to deploy — Space is already up to date."
else
  git commit -m "Deploy SmartStock AI"
  git push
fi

echo ""
echo "✅ Push complete!"
echo "Check build logs here : ${SPACE_URL}"
echo "Professor presentation link (once 'Running'):"
echo "  ${LIVE_URL}"
