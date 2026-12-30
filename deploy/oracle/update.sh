#!/usr/bin/env bash
# Move to the newest version on GitHub, and back again if it does not work here.
#
# Updates are started by a person, never automatically. A live model should
# not change because someone, or something, pushed to GitHub overnight.
set -Eeuo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
[ "$(id -u)" = 0 ] || stop "run this with: sudo alpha-engine update"

CHECKS_API=${ALPHA_CHECKS_API:-https://api.github.com/repos/ESAssociates/alpha-engine/commits}

# Did GitHub run the full test suite on this exact version, and did it pass?
tests_passed() {
    curl -fsS -m 20 "$CHECKS_API/$1/check-runs" | "$VENV/bin/python" -c '
import json, sys
runs = [r for r in json.load(sys.stdin)["check_runs"] if r["name"] == "test"]
if not runs:
    sys.exit("GitHub has not tested this version yet. Try again in 5 minutes.")
if any(r["status"] != "completed" for r in runs):
    sys.exit("GitHub is still testing this version. Try again in 5 minutes.")
if any(r["conclusion"] != "success" for r in runs):
    sys.exit("The tests FAILED on this version, so it will not be installed.")
'
}

install_version() {
    git -C "$APP" reset -q --hard "$1"
    nice -n 10 "$VENV/bin/python" -m pip install -q --disable-pip-version-check \
        --no-cache-dir --only-binary :all: -r "$APP/deploy/requirements.lock"
    nice -n 10 "$VENV/bin/python" -m pip install -q --disable-pip-version-check \
        --no-cache-dir --no-deps -e "$APP"
    local unit
    for unit in "${UNITS[@]}"; do
        install -m 644 "$APP/deploy/oracle/systemd/$unit" "$UNIT_DIR/$unit"
    done
    systemctl daemon-reload
}

# Wrapped in a function so bash has read the whole file before git replaces it.
main() {
    local old new
    old=$(git -C "$APP" rev-parse HEAD)
    git -C "$APP" fetch -q origin main
    new=$(git -C "$APP" rev-parse origin/main)
    if [ "$old" = "$new" ]; then
        note "Already on the newest version."
        return
    fi
    say "New in this version:"
    git -C "$APP" log --format='  - %s' "$old..$new"
    tests_passed "$new" || stop "still running the version you had; nothing changed."

    say "Installing"
    as_model backup --dir "$DATA/backups"
    if install_version "$new" && as_model init-db && as_model trades >/dev/null; then
        say "Updated. The next scheduled scan will use the new version."
    else
        note "The new version did not work here. Going back to the one you had."
        install_version "$old"
        stop "the update was undone. Your trades are safe. Please tell Claude."
    fi
}

main "$@"
exit
