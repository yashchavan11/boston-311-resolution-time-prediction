#!/usr/bin/env bash
# One encrypted file holding what exists on one computer only: the City's files the final evaluation ran on,
# and the salt behind the stored forecasts that the 30-day check of 20 January 2027 needs.
#
#   bash deploy/backup_inputs.sh make  <project folder> <destination folder>
#   bash deploy/backup_inputs.sh check <project folder> <archive file>
#
# Run it yourself in Git Bash. gpg asks you for a passphrase of your choosing (twice when making, once when
# checking). Keep the passphrase in your password manager: without it the archive cannot be opened, by anybody.
# Then copy the archive to a second place, such as an external drive or a cloud drive.
#
# What goes in: data/snapshots/runs (the snapshot records), data/snapshots/blobs (the City's files as downloaded)
# and data/ops/match_salt. Beside the archive a list of the files with their checksums is written. The salt is
# listed by name and size only: nothing derived from it is written anywhere outside the archive.
#
# "check" opens the archive into a temporary folder, compares every file with the list and the salt with the one
# in the project folder, and deletes the temporary folder again. Nothing is printed from inside any file.
set -euo pipefail
command=${1:-}; project=${2:-}; third=${3:-}
[[ -d "$project/data/snapshots/blobs" && -f "$project/data/ops/match_salt" ]] || { echo "That folder does not hold data/snapshots/blobs and data/ops/match_salt."; exit 2; }
batch=()
if [[ -n "${B311_TEST_PASSPHRASE:-}" ]]; then batch=(--batch --pinentry-mode loopback --passphrase "$B311_TEST_PASSPHRASE"); fi   # for the tests of this script only

case "$command" in
  make)
    destination=$third
    [[ -n "$destination" ]] || { echo "Give a destination folder."; exit 2; }
    mkdir -p "$destination"
    stamp=$(date +%Y%m%d)
    archive="$destination/b311-evaluation-inputs-$stamp.tar.gz.gpg"
    list="$destination/b311-evaluation-inputs-$stamp.contents.txt"
    [[ ! -e "$archive" ]] || { echo "An archive of today is already there. It was left alone."; exit 1; }
    ( cd "$project" && find data/snapshots/runs data/snapshots/blobs -type f | LC_ALL=C sort | xargs -d '\n' sha256sum ) > "$list"
    echo "data/ops/match_salt  $(wc -c < "$project/data/ops/match_salt" | tr -d ' ') bytes (listed by size only)" >> "$list"
    files=$(( $(wc -l < "$list") ))
    echo "Packing $files files. gpg will now ask for a passphrase."
    ( cd "$project" && tar -czf - data/snapshots/runs data/snapshots/blobs data/ops/match_salt ) | gpg "${batch[@]}" --symmetric --cipher-algo AES256 --output "$archive"
    echo "Made $(basename "$archive"), $(( $(wc -c < "$archive") / 1048576 )) MB, with the list $(basename "$list")."
    echo "Now run the check, then copy both files to a second place."
    ;;
  check)
    archive=$third
    [[ -f "$archive" ]] || { echo "Give the archive file."; exit 2; }
    list="${archive%.tar.gz.gpg}.contents.txt"
    [[ -f "$list" ]] || { echo "The list that belongs to the archive is not beside it."; exit 2; }
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    echo "Opening the archive. gpg will ask for the passphrase."
    gpg "${batch[@]}" --decrypt "$archive" 2>/dev/null | tar -xzf - -C "$scratch" 2>/dev/null || { echo "The archive did not open. Wrong passphrase, or a damaged file."; exit 1; }
    if ! ( cd "$scratch" && grep -v 'listed by size only' "$list" | sha256sum --check --quiet --strict - ) > /dev/null 2>&1; then
      echo "A file in the archive does not match the list."; exit 1
    fi
    cmp -s "$scratch/data/ops/match_salt" "$project/data/ops/match_salt" || { echo "The salt in the archive is not the one in the project folder."; exit 1; }
    echo "The archive opens. All $(( $(wc -l < "$list") )) files match the list, and the salt is the one in the project folder."
    ;;
  *)
    echo "Use: make <project folder> <destination folder>, or check <project folder> <archive file>"
    exit 2
    ;;
esac
