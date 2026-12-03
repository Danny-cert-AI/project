#!/bin/sh
# Build MILESTONE3.docx from MILESTONE3.md. Run from the project root.
# Page size (A4) and margins come from report/reference.docx.
set -eu

pandoc MILESTONE3.md \
  --from markdown \
  --to docx \
  --reference-doc report/reference.docx \
  --resource-path . \
  --output MILESTONE3.docx

echo "wrote MILESTONE3.docx"
