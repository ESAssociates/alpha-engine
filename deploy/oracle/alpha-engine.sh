#!/usr/bin/env bash
# The one command for looking after Alpha Engine: sudo alpha-engine <word>
set -Eeuo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"

usage() {
    cat <<'EOF'
sudo alpha-engine signals     send me what can be traded right now
sudo alpha-engine status      is it running, when did it last run, what is next
sudo alpha-engine trades      every trade, with the profit re-checked
sudo alpha-engine journal     every signal, taken or declined, and why
sudo alpha-engine run         run a scan now (about 6 minutes)
sudo alpha-engine binance     can this computer read Binance's prices?
sudo alpha-engine logs        the last messages it printed
sudo alpha-engine backup      send a copy of all trades to Telegram now
sudo alpha-engine update      get the newest version, only if its tests passed
sudo alpha-engine secrets     change the Telegram details or the silence alarm
sudo alpha-engine off | on    pause it, or start it again
sudo alpha-engine uninstall   remove it, but keep your trades
EOF
}

scan_is_running() {
    [ "$(systemctl show -P ActiveState alpha-scan.service)" = activating ]
}

show_status() {
    local result finished
    if systemctl is-enabled -q alpha-scan.timer 2>/dev/null && systemctl is-active -q alpha-scan.timer; then
        say "Alpha Engine is ON"
    else
        say "Alpha Engine is OFF (switch it on with: sudo alpha-engine on)"
    fi
    if scan_is_running; then
        note "A scan is running right now."
    fi
    result=$(systemctl show -P Result alpha-scan.service)
    finished=$(systemctl show -P ExecMainExitTimestamp alpha-scan.service)
    note "Last scan:  ${finished:-not since this computer started} (${result})"
    note "Next scan:  $(systemctl show -P NextElapseUSecRealtime alpha-scan.timer)"
    note "Version:    $(git -C "$APP" log -1 --format='%h, %cd' --date=format:'%d %b %Y')"
    note "Backups:    $(find "$DATA/backups" -name '*.sqlite3.gz' | wc -l) daily copies on this machine"
    # shellcheck disable=SC1090
    if (. "$ENV_FILE" && [ -n "${HEALTHCHECK_URL:-}" ]); then
        note "Silence alarm: on"
    else
        note "Silence alarm: NOT set up (sudo alpha-engine secrets)"
    fi
    as_model performance
}

if [ "$(id -u)" != 0 ]; then
    exec sudo /bin/bash "${BASH_SOURCE[0]}" "$@"
fi

word=${1:-help}
[ $# -eq 0 ] || shift
case "$word" in
status) show_status ;;
signals)
    # Two at once would need more memory than this small machine can spare.
    if scan_is_running; then
        note "A scan is running right now. Its messages reach Telegram in a few minutes."
    else
        as_model send-signals "$@"
    fi
    ;;
trades | journal | binance) as_model "$word" "$@" ;;
run)
    note "Scanning. This takes about 6 minutes; the result comes to Telegram."
    systemctl start alpha-scan.service || stop "the scan failed. See: sudo alpha-engine logs"
    note "Finished."
    ;;
logs) journalctl -u 'alpha-scan*' -u 'alpha-weekly*' -u 'alpha-alert*' -n "${1:-80}" --no-pager -o short-iso ;;
backup) as_model backup --dir "$DATA/backups" --telegram ;;
update) exec /bin/bash "$here/update.sh" ;;
secrets) exec /bin/bash "$here/configure.sh" ;;
off)
    systemctl disable -q --now "${TIMERS[@]}"
    note "Paused. Nothing is deleted."
    ;;
on)
    systemctl enable -q --now "${TIMERS[@]}"
    note "Running again."
    ;;
uninstall)
    systemctl disable -q --now "${TIMERS[@]}" || true
    for unit in "${UNITS[@]}"; do rm -f "${UNIT_DIR:?}/$unit"; done
    systemctl daemon-reload
    rm -rf "${APP_HOME:?}" /usr/local/bin/alpha-engine
    note "Removed. Your trades and settings are still in $DATA and $CONF_DIR."
    ;;
help | -h | --help) usage ;;
*)
    usage
    stop "I do not know the word '$word'"
    ;;
esac
