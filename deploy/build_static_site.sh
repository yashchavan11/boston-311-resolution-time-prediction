#!/bin/sh
# Local convenience wrapper. The resulting folder opens without a host.
set -eu
if [ "$#" -ne 1 ]; then
    printf '%s\n' 'Usage: sh deploy/build_static_site.sh NEW_FOLDER' >&2
    exit 2
fi
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python -I -B "$here/../benchmarks/service/invented_city.py" portable "$1"
