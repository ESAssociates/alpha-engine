#!/usr/bin/env bash
# One scheduled job, started by systemd as the model's own user.
#
#   job.sh scan            prices -> scores -> signals -> paper trades -> Telegram
#   job.sh weekly          weekly report and off-machine copy of all trades
#   job.sh alert <unit>    tell the owner that <unit> failed
set -Eeuo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

alpha() { "$VENV/bin/alpha" "$@"; }

# Tell an outside service that we are alive. If these pings stop, IT raises
# the alarm. Nothing on this machine can report that this machine is off,
# which is how the model was silent for 55 days without anyone knowing.
ping_monitor() {
    [ -n "${HEALTHCHECK_URL:-}" ] || return 0
    curl -fsS -m 10 --retry 3 -o /dev/null "$HEALTHCHECK_URL${1:-}" ||
        echo "the silence alarm could not be reached this time"
}

# The scan and the weekly report share one database; let one finish first.
take_turn() {
    exec 9>"$DATA/.lock"
    flock -w 1800 9 || stop "another Alpha Engine job has been running for 30 minutes"
}

case "${1:-}" in
scan)
    trap 'ping_monitor /fail' ERR
    take_turn
    alpha init-db
    alpha run-cycle
    alpha backup --dir "$DATA/backups" --keep "${BACKUP_KEEP:-14}"
    ping_monitor
    ;;
weekly)
    take_turn
    alpha performance
    report=$DATA/reports/weekly-report.html
    if [ -n "${SMTP_PASSWORD:-}" ]; then
        alpha report --out "$report" --email
    else
        alpha report --out "$report"
    fi
    alpha send-file "$report" --caption "Weekly report. Open it in your browser."
    alpha backup --dir "$DATA/backups" --keep "${BACKUP_KEEP:-14}" --telegram
    ;;
alert)
    alpha notify "Alpha Engine: ${2:-a job} had a problem on the Oracle computer. It will try again at its next scheduled time. If you see this twice in a row, tell Claude."
    ;;
*)
    stop "usage: job.sh scan | weekly | alert <unit>"
    ;;
esac
