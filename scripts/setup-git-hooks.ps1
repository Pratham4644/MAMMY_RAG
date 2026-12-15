# One-time per clone: route git hooks to .githooks (strips Cursor co-author trailers).
Set-Location (Split-Path $PSScriptRoot -Parent)
git config core.hooksPath .githooks
Write-Host "core.hooksPath set to .githooks"