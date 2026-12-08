#!/bin/sh
set -eu

pandoc MILESTONE3.md \
  --from markdown \
  --to docx \
  --reference-doc report/reference.docx \
  --resource-path . \
  --output MILESTONE3.docx

echo "wrote MILESTONE3.docx"
