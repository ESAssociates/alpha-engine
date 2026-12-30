#!/usr/bin/env bash
# Install Alpha Engine on an Ubuntu or Oracle Linux machine, or update it.
#
#   curl -fsSL https://raw.githubusercontent.com/ESAssociates/alpha-engine/main/deploy/oracle/install.sh | sudo bash
#
# It is safe to run again: settings, trades and prices are kept.
#
# On a new machine, start from a backup by adding its path:  ... | sudo bash -s -- trades.csv
#
# Everything it creates:
#   /opt/alpha-engine                    the program
#   /etc/alpha-engine                    the Telegram details
#   /var/lib/alpha-engine                trades, prices, backups
#   /etc/systemd/system/alpha-*          the schedule
#   /usr/local/bin/alpha-engine          the command for looking after it
#   a user called alpha-engine           cannot log in, owns nothing else
#
# It does not change, restart or read anything else on the machine.
set -Eeuo pipefail

REPO_URL=${ALPHA_REPO_URL:-https://github.com/ESAssociates/alpha-engine.git}
BRANCH=${ALPHA_BRANCH:-main}
APP_HOME=/opt/alpha-engine
APP=$APP_HOME/app
VENV=$APP_HOME/venv
MIN_FREE_MB=450
MIN_DISK_MB=2000
PY=""

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() {
    trap - ERR
    printf '\nSTOPPED: %s\n' "$*" >&2
    exit 1
}
on_error() {
    fail "step failed near line $1. Nothing outside Alpha Engine was changed. Please copy the last 20 lines on this screen and send them to Claude."
}

find_python() {
    local candidate
    for candidate in python3.12 python3.13 python3.11 python3; do
        if command -v "$candidate" >/dev/null &&
            "$candidate" -c 'import sys, venv, ensurepip; sys.exit(not (3, 11) <= sys.version_info < (3, 14))' 2>/dev/null; then
            PY=$candidate
            return 0
        fi
    done
    return 1
}

check_machine() {
    step "Checking this computer"
    [ "$(id -u)" = 0 ] || fail "administrator rights are needed. Run the same command with 'sudo bash' at the end."
    [ -d /run/systemd/system ] || fail "this machine does not use systemd, which the schedule needs."
    local free disk
    free=$(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    disk=$(df -Pm /opt | awk 'NR == 2 {print $4}')
    echo "    free memory: ${free} MB, free disk: ${disk} MB"
    [ "$free" -ge "$MIN_FREE_MB" ] || fail "only ${free} MB of memory is free and this needs ${MIN_FREE_MB} MB. Installing could slow down or stop the other work on this machine, so I have not."
    [ "$disk" -ge "$MIN_DISK_MB" ] || fail "only ${disk} MB of disk is free and this needs ${MIN_DISK_MB} MB."
}

install_packages() {
    local need=()
    command -v git >/dev/null || need+=(git)
    command -v curl >/dev/null || need+=(curl)
    find_python || need+=(python)
    [ "${#need[@]}" -gt 0 ] || return 0

    step "Installing: ${need[*]}"
    if command -v apt-get >/dev/null; then
        # Ubuntu normally restarts other services after an install. Other
        # work runs on this machine, so that is switched off here.
        export DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1
        # Ubuntu updates itself in the background; wait for it, do not fail.
        apt-get update -qq
        apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends \
            "${need[@]/#python/python3-venv}" </dev/null
    elif command -v dnf >/dev/null; then
        dnf install -y -q "${need[@]/#python/python3.12}" </dev/null
    else
        fail "I do not know how to install software on this kind of Linux."
    fi
    find_python || fail "no suitable Python (3.11 to 3.13) could be installed."
}

get_code() {
    step "Getting the model"
    if [ -d "$APP/.git" ]; then
        git -C "$APP" fetch -q origin "$BRANCH"
        git -C "$APP" reset -q --hard "origin/$BRANCH"
    else
        mkdir -p "$APP_HOME"
        git clone -q --branch "$BRANCH" "$REPO_URL" "$APP"
    fi
    git -C "$APP" log -1 --format='    version %h from %cd' --date=format:'%d %b %Y'
}

make_python() {
    step "Installing its Python software (2 to 4 minutes on a small machine)"
    [ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
    # Exact versions, ready-made packages only: nothing is compiled, which
    # a machine this size could not do without starving everything else.
    nice -n 10 "$VENV/bin/python" -m pip install -q --disable-pip-version-check \
        --no-cache-dir --only-binary :all: -r "$APP/deploy/requirements.lock"
    nice -n 10 "$VENV/bin/python" -m pip install -q --disable-pip-version-check \
        --no-cache-dir --no-deps -e "$APP"
    "$VENV/bin/python" -m pip check >/dev/null
}

make_home() {
    if ! id "$MODEL_USER" >/dev/null 2>&1; then
        useradd --system --user-group --home-dir "$DATA" --shell /usr/sbin/nologin "$MODEL_USER"
    fi
    install -d -o "$MODEL_USER" -g "$MODEL_USER" -m 750 "$DATA" "$DATA/backups" "$DATA/reports"
    install -d -o root -g "$MODEL_USER" -m 750 "$CONF_DIR"
}

ask_settings() {
    # If the connection drops halfway through the questions, a half-filled
    # file is left behind. Keeping that would mean a model that runs and
    # never says a word, so anything incomplete is asked again.
    if grep -Eqs '^TELEGRAM_BOT_TOKEN="[^"]+"' "$ENV_FILE" &&
        grep -Eqs '^TELEGRAM_CHAT_ID="[^"]+"' "$ENV_FILE"; then
        step "Keeping the Telegram details already saved"
    else
        step "Connecting Telegram"
        bash "$APP/deploy/oracle/configure.sh"
    fi
}

load_trades() {
    step "Putting your trade record in place"
    local record=$SEED
    if [ -n "${1:-}" ]; then
        # The model's own user cannot read other people's folders, so hand
        # it a copy.
        record=$DATA/restore.csv
        install -o "$MODEL_USER" -g "$MODEL_USER" -m 640 "$1" "$record"
    fi
    as_model init-db
    as_model restore-ledger "$record"
}

set_schedule() {
    step "Switching on the schedule"
    local unit
    for unit in "${UNITS[@]}"; do
        install -m 644 "$APP/deploy/oracle/systemd/$unit" "$UNIT_DIR/$unit"
    done
    install -d -m 755 /usr/local/bin
    printf '#!/bin/sh\nexec /bin/bash %s/deploy/oracle/alpha-engine.sh "$@"\n' "$APP" >/usr/local/bin/alpha-engine
    chmod 755 /usr/local/bin/alpha-engine
    systemctl daemon-reload
    systemctl enable -q --now "${TIMERS[@]}"
}

first_scan() {
    step "Running the first scan now"
    echo "    It downloads about two years of prices, so the first one takes 6 to 10 minutes."
    echo "    You can leave this window open and wait."
    if systemctl start alpha-scan.service; then
        step "Done. Alpha Engine is live on this computer."
        echo "    Check Telegram: a message called 'Alpha Engine cycle complete' should be there."
        echo "    It now runs every 4 hours on its own. You can close this window."
        echo "    To look at it any time:  sudo alpha-engine status"
    else
        journalctl -u alpha-scan.service -n 25 --no-pager -o cat || true
        fail "everything is installed and scheduled, but the first scan failed. Please copy the lines above and send them to Claude."
    fi
}

main() {
    trap 'on_error $LINENO' ERR
    [ -z "${1:-}" ] || [ -f "$1" ] || fail "there is no file called $1"
    check_machine
    install_packages
    get_code
    make_python
    # shellcheck source=common.sh
    . "$APP/deploy/oracle/common.sh"
    make_home
    ask_settings
    load_trades "${1:-}"
    set_schedule
    first_scan
}

# The last line starts everything, so a half-downloaded file does nothing.
main "$@"
