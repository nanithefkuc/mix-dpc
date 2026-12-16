#!/usr/bin/env bash
# Advisory pre-release audit of release-target Issue labels and open PRs (U9).
# Always exits 0 on advisory findings so intentional releases without open PRs
# remain unblocked.
set -euo pipefail

version="${1:-}"
base="${2:-}"
if [[ -z "${version}" ]]; then
    echo "usage: release-preflight.sh <X.Y.Z> [base-branch]" >&2
    exit 2
fi
version="${version#v}"
major="${version%%.*}"
if [[ -z "${base}" ]]; then
    if git show-ref --verify --quiet "refs/remotes/origin/v${major}"; then
        base="v${major}"
    else
        base="main"
    fi
fi

repo="${GITHUB_REPOSITORY:-}"
if [[ -z "${repo}" ]]; then
    url=$(git remote get-url origin 2>/dev/null || true)
    repo=$(sed -E 's#.*github\.com[:/]([^/]+/[^/.]+)(\.git)?$#\1#' <<<"${url}")
fi

out() {
    printf '%s\n' "$*"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        printf '%s\n' "$*" >> "${GITHUB_STEP_SUMMARY}"
    fi
}

out "## Release Preflight (Advisory): \`v${version}\` (base: \`${base}\`)"
out ""

if git rev-parse --verify --quiet origin/main >/dev/null 2>&1 \
    && git rev-parse --verify --quiet "origin/${base}" >/dev/null 2>&1; then
    if git merge-base --is-ancestor origin/main "origin/${base}"; then
        out "- Branch hygiene: \`origin/${base}\` is a clean fast-forward of \`origin/main\`."
    else
        out "- **Warning:** \`origin/${base}\` is NOT a fast-forward of \`origin/main\`—reconcile before releasing."
    fi
fi

next_major="v$((major + 1))"
if git show-ref --verify --quiet "refs/remotes/origin/${next_major}"; then
    out "- Next-major line \`origin/${next_major}\` exists: remember to forward-merge \`${base}\` into \`${next_major}\` after release."
fi

if ! command -v gh >/dev/null 2>&1 || [[ -z "${repo}" ]]; then
    out "- Skipping GitHub Issue/PR lookup (\`gh\` unavailable or origin repo unresolved)."
    exit 0
fi

out ""
out "### Open Issues targeted at \`release:${version}\`"
open_ver=$(gh issue list -R "${repo}" --state open --label "release:${version}" --limit 50 \
    --json number,title --jq '.[] | "- #\(.number): \(.title)"' 2>/dev/null || true)
out "${open_ver:-- None}"

out ""
out "### Open Issues targeted at \`release:next\`"
open_next=$(gh issue list -R "${repo}" --state open --label "release:next" --limit 50 \
    --json number,title --jq '.[] | "- #\(.number): \(.title)"' 2>/dev/null || true)
out "${open_next:-- None}"

out ""
out "### Closed Issues labeled \`release:${version}\` or \`release:next\` (swap \`release:next\` -> \`release:${version}\` after tagging)"
closed_ver=$(gh issue list -R "${repo}" --state closed --label "release:${version}" --limit 50 \
    --json number,title --jq '.[] | "- #\(.number) [release:'"${version}"']: \(.title)"' 2>/dev/null || true)
closed_next=$(gh issue list -R "${repo}" --state closed --label "release:next" --limit 50 \
    --json number,title --jq '.[] | "- #\(.number) [release:next]: \(.title)"' 2>/dev/null || true)
combined_closed=$(printf '%s\n%s\n' "${closed_ver}" "${closed_next}" | sed '/^$/d')
out "${combined_closed:-- None}"

out ""
out "### Open PRs targeting \`${base}\`"
open_prs=$(gh pr list -R "${repo}" --state open --base "${base}" --limit 50 \
    --json number,title,headRefName,isDraft \
    --jq '.[] | "- PR #\(.number) (`\(.headRefName)`\(if .isDraft then ", draft" else "" end)): \(.title)"' 2>/dev/null || true)
out "${open_prs:-- None}"
