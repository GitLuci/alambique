#!/bin/sh
# Install the versioned pre-commit hook into this clone.
set -e
root=$(git rev-parse --show-toplevel)
cp "$root/scripts/pre-commit" "$(git rev-parse --git-path hooks)/pre-commit"
chmod +x "$(git rev-parse --git-path hooks)/pre-commit"
echo "pre-commit hook installed"
