# Paths and helpers shared by the scripts in this folder. Sourced, never run.
# shellcheck shell=bash
# shellcheck disable=SC2034  # used by the scripts that source this file

APP_HOME=/opt/alpha-engine
APP=$APP_HOME/app
VENV=$APP_HOME/venv
CONF_DIR=/etc/alpha-engine
ENV_FILE=$CONF_DIR/alpha.env
DATA=/var/lib/alpha-engine
UNIT_DIR=/etc/systemd/system
MODEL_USER=alpha-engine
UNITS=(alpha-scan.service alpha-scan.timer alpha-weekly.service alpha-weekly.timer alpha-alert@.service)
TIMERS=(alpha-scan.timer alpha-weekly.timer)
SEED=$APP/deploy/paper-trades-2026-11-05.csv

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
note() { printf '  %s\n' "$*"; }
stop() {
    printf '\nSTOPPED: %s\n' "$*" >&2
    exit 1
}

# Run one `alpha` command as the model's own user, with its settings loaded.
# That user cannot touch other programs on this machine, and the settings
# never appear on a command line, where other users could see them.
as_model() {
    # shellcheck disable=SC2016  # expanded by the inner shell on purpose
    runuser -u "$MODEL_USER" -- /bin/bash -c '
        set -a; . "$1"; set +a
        cd "$2"; shift 2
        exec /opt/alpha-engine/venv/bin/alpha "$@"
    ' alpha "$ENV_FILE" "$DATA" "$@"
}
