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

# What GitHub says about the full test suite on this exact version.
test_state() {
    curl -fsS -m 20 "$CHECKS_API/$1/check-runs" 2>/dev/null | "$VENV/bin/python" -c '
import json, sys
runs = [r for r in json.load(sys.stdin)["check_runs"] if r["name"] == "test"]
if not runs or any(r["status"] != "completed" for r in runs):
    print("running")
elif all(r["conclusion"] == "success" for r in runs):
    print("passed")
else:
    print("failed")
' 2>/dev/null || echo unknown
}

# Testing starts when a version is uploaded and takes about two minutes, so
# someone who uploads and updates straight away only has to wait here. GitHub
# answers 60 questions an hour, which is why this does not ask more often.
wait_for_tests() {
    local try
    for ((try = 0; try < ${ALPHA_WAIT_TRIES:-30}; try++)); do
        case "$(test_state "$1")" in
        passed)
            [ "$try" = 0 ] || printf '\n'
            return 0
            ;;
        failed) stop "the tests FAILED on this version, so it was not installed. Please tell Claude." ;;
        esac
        if [ "$try" = 0 ]; then
            note "GitHub is still testing this version. I will wait for it, usually 2 to 3 minutes."
            printf '  '
        fi
        printf '.'
        sleep "${ALPHA_WAIT_SECONDS:-20}"
    done
    printf '\n'
    stop "GitHub has not finished testing yet, so nothing was changed. Run this again later."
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
    wait_for_tests "$new"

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
