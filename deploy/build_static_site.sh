#!/bin/sh
# Build the front end as plain files, to be hosted separately from the estimate API.
#
# Why: a free API host sleeps when nobody uses it and takes about a minute to wake. Served from a
# static host, the page itself appears at once, explains what is happening and keeps trying, instead
# of the visitor staring at the host's own waiting screen.
#
# The files are the same ones the API serves (b311/serving/static). Two things are added: the
# address of the API, and a content security policy that lets the page talk to that address only.
#
#   B311_API_HOST=api.example.org sh deploy/build_static_site.sh        # writes ./site
#   B311_API_BASE=https://api.example.org sh deploy/build_static_site.sh out-folder
#
# For a staging copy, two more:
#   B311_SITE_NOTICE="Staging copy. Not the public site."   shown at the top of the page
#   B311_NOINDEX=1                                           asks search engines not to list the page
#
# The operator page is not included. It stays on the API's own address.
set -eu

# A managed site must use the exact source approved for the API. A test
# build cannot opt a managed host into the loopback-only path.
if [ "${RENDER+x}${RENDER_SERVICE_ID+x}${RENDER_GIT_COMMIT+x}${B311_APPROVED_PRODUCT_SHA+x}" != "" ]; then
  case "${RENDER_GIT_COMMIT:-}" in
    *[!0-9a-f]*|'') echo "Unverified build revision." >&2; exit 1;;
  esac
  if [ "${#RENDER_GIT_COMMIT}" -ne 40 ] || [ "$RENDER_GIT_COMMIT" != "${B311_APPROVED_PRODUCT_SHA:-}" ] || [ -n "${B311_LOCAL_TEST:-}" ]; then
    echo "This site needs the approved revision and a managed API." >&2
    exit 1
  fi
fi

out="${1:-site}"
src="b311/serving/static"
base="${B311_API_BASE:-}"
if [ -z "$base" ] && [ -n "${B311_API_HOST:-}" ]; then base="https://${B311_API_HOST}"; fi

# Reject control characters before line-oriented validation of the CSP origin.
case "$base" in *[![:print:]]*) echo "Invalid API origin." >&2; exit 1;; esac
# The address is written into a script file and a policy, so it must be a plain address and nothing else.
if echo "$base" | grep -Eq '^https://[A-Za-z0-9.-]+(:[0-9]+)?$'; then :
elif [ "${B311_LOCAL_TEST:-}" = "1" ] && echo "$base" | grep -Eq '^http://(127\.0\.0\.1|localhost):[0-9]+$'; then :
else
  echo "Set B311_API_HOST (a host name) or B311_API_BASE (https://host)." >&2
  exit 1
fi

# The notice is written into a script file as well, so it may hold plain words and simple punctuation only.
notice="${B311_SITE_NOTICE:-}"
case "$notice" in *[![:print:]]*) echo "Invalid site notice." >&2; exit 1;; esac
if [ -n "$notice" ] && ! echo "$notice" | grep -Eq "^[A-Za-z0-9 .,:()-]{1,200}$"; then
  echo "B311_SITE_NOTICE may hold letters, digits, spaces and . , : ( ) - only" >&2
  exit 1
fi

# Never erase an existing checkout, recording, or other user-selected directory.
if [ -L "$out" ] || { [ -e "$out" ] && { [ ! -d "$out" ] || [ -n "$(ls -A "$out")" ]; }; }; then
  echo "Choose a new or empty directory for the static build." >&2
  exit 1
fi
mkdir -p "$out/static" "$out/methodology"
cp "$src/core.js" "$src/app.js" "$src/methodology.js" "$src/styles.css" "$out/static/"
printf '/* Written by deploy/build_static_site.sh: where the estimate API lives. */\nwindow.B311_CONFIG = { apiBase: "%s", notice: "%s" };\n' "$base" "$notice" > "$out/static/config.js"

robots=""
if [ "${B311_NOINDEX:-}" = "1" ]; then robots="noindex, nofollow"; fi

policy="default-src 'self'; connect-src 'self' $base; img-src 'self' data:; style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'none'"
for page in index methodology; do
  if [ "$page" = "index" ]; then target="$out/index.html"; else target="$out/methodology/index.html"; fi
  awk -v policy="$policy" -v robots="$robots" '{ print } /<meta charset="utf-8">/ {
      print "  <meta http-equiv=\"Content-Security-Policy\" content=\"" policy "\">"
      print "  <meta name=\"referrer\" content=\"no-referrer\">"
      if (robots != "") print "  <meta name=\"robots\" content=\"" robots "\">"
    }' "$src/$page.html" > "$target"
  grep -q 'Content-Security-Policy' "$target" || { echo "could not add the policy to $page.html" >&2; exit 1; }
done

echo "front end written to $out, talking to $base"
ls -R "$out"
