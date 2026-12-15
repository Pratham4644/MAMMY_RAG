# Rewrite commit messages on the current branch to remove Cursor co-author lines, then force-push.
# Only run if GitHub still lists cursoragent after disabling Cursor attribution.
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$filter = @'
sed "/^Co-authored-by:.*cursoragent@cursor.com/d;/^Co-authored-by:.*[Cc]ursor/d;/^Made-with:.*[Cc]ursor/d"
'@

Write-Host "This rewrites commit messages on HEAD and changes SHAs."
Write-Host "After it finishes, run: git push --force-with-lease origin main"
$confirm = Read-Host "Continue? (yes/no)"
if ($confirm -ne "yes") { exit 1 }

git filter-branch -f --msg-filter $filter HEAD
git for-each-ref --format="delete %(refname)" refs/original | git update-ref --stdin 2>$null
git reflog expire --expire=now --all
git gc --prune=now --quiet
Write-Host "Done. Verify with: git log -1 --format=%B"
Write-Host "Then: git push --force-with-lease origin main"