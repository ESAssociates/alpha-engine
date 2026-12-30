#!/usr/bin/env bash
# Ask for the Telegram details and save them where only the model can read them.
# Run by the installer, and again any time with: sudo alpha-engine secrets
set -Eeuo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
[ "$(id -u)" = 0 ] || stop "run this with: sudo alpha-engine secrets"

# The installer is piped into bash, so its own input is the script itself.
# Answers must come from the keyboard.
exec 3<"${ALPHA_ANSWERS:-/dev/tty}" || stop "this needs a keyboard; run it in a normal terminal window"

TELEGRAM_BOT_TOKEN=""
TELEGRAM_CHAT_ID=""
HEALTHCHECK_URL=""
# shellcheck disable=SC1090
[ ! -f "$ENV_FILE" ] || . "$ENV_FILE"

save() {
    local tmp
    tmp=$(mktemp "$CONF_DIR/.alpha.env.XXXXXX")
    chmod 640 "$tmp"
    chown "root:$MODEL_USER" "$tmp"
    cat >"$tmp" <<EOF
# Settings for Alpha Engine. Change them with: sudo alpha-engine secrets
DATABASE_URL="sqlite:///$DATA/alpha_engine.sqlite3"
EXCHANGE_ID="${EXCHANGE_ID:-kraken}"
ENVIRONMENT="production"
TELEGRAM_BOT_TOKEN="$TELEGRAM_BOT_TOKEN"
TELEGRAM_CHAT_ID="$TELEGRAM_CHAT_ID"
HEALTHCHECK_URL="$HEALTHCHECK_URL"
SMTP_HOST="${SMTP_HOST:-}"
SMTP_PORT="${SMTP_PORT:-465}"
SMTP_USER="${SMTP_USER:-}"
SMTP_PASSWORD="${SMTP_PASSWORD:-}"
EMAIL_TO="${EMAIL_TO:-}"
EOF
    mv -f "$tmp" "$ENV_FILE"
}

ask_token() {
    local answer
    say "1 of 3: your Telegram bot token"
    note "In Telegram open @BotFather, send /mybots, choose your bot, tap API Token, copy it."
    note "Paste it here and press Enter. Nothing will show while you paste. That is normal."
    [ -z "$TELEGRAM_BOT_TOKEN" ] || note "(Press Enter alone to keep the token already saved.)"
    while true; do
        printf '  Token: '
        IFS= read -rs -u 3 answer || stop "no token was entered"
        printf '\n'
        answer=${answer//[[:space:]]/}
        [ -n "$answer" ] || answer=$TELEGRAM_BOT_TOKEN
        if [[ $answer =~ ^[0-9]+:[A-Za-z0-9_-]{20,}$ ]]; then
            TELEGRAM_BOT_TOKEN=$answer
            return
        fi
        note "That does not look like a bot token. It has numbers, a colon, then letters. Try again."
    done
}

# Finding the chat id by hand is the step people get stuck on, so offer to do it.
find_chat() {
    local raw found count choice
    note "In your Telegram group, send any message (for example: hi)."
    printf '  Then come back here and press Enter. '
    IFS= read -r -u 3 _ || true
    save
    if ! raw=$(as_model telegram-chats); then
        note "That did not work, so let us enter the token again."
        TELEGRAM_BOT_TOKEN=""
        ask_token
        return 1
    fi
    found=$(printf '%s\n' "$raw" | grep -E $'^-?[0-9]+\t' || true)
    count=$(printf '%s' "$found" | grep -c . || true)
    if [ "$count" = 0 ]; then
        note "I could not see any message yet. Send another one, then try again."
        return 1
    fi
    choice=1
    if [ "$count" -gt 1 ]; then
        note "Your bot is in more than one chat:"
        printf '%s\n' "$found" | cut -f2 | cat -n
        printf '  Type the number of the one to use: '
        IFS= read -r -u 3 choice || true
        [[ $choice =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "$count" ] || return 1
    fi
    TELEGRAM_CHAT_ID=$(printf '%s\n' "$found" | sed -n "${choice}p" | cut -f1)
    note "Using: $(printf '%s\n' "$found" | sed -n "${choice}p" | cut -f2)"
}

ask_chat() {
    local answer
    say "2 of 3: which Telegram chat should get the messages?"
    note "Paste your chat ID, or just press Enter and I will find it for you."
    [ -z "$TELEGRAM_CHAT_ID" ] || note "(The saved one is $TELEGRAM_CHAT_ID. Type keep to keep it.)"
    while true; do
        printf '  Chat ID: '
        IFS= read -r -u 3 answer || stop "no chat was chosen"
        answer=${answer//[[:space:]]/}
        if [ "$answer" = keep ] && [ -n "$TELEGRAM_CHAT_ID" ]; then
            return
        elif [ -z "$answer" ]; then
            if find_chat; then return; fi
            note "Paste the chat ID, or press Enter to try finding it again."
        elif [[ $answer =~ ^(-?[0-9]+|@[A-Za-z0-9_]+)$ ]]; then
            TELEGRAM_CHAT_ID=$answer
            return
        else
            note "A chat ID is a number, often starting with a minus sign. Try again."
        fi
    done
}

ask_monitor() {
    local answer
    say "3 of 3 (optional): the silence alarm"
    note "This warns you if this computer itself is ever switched off."
    note "Press Enter to skip it. You can add it later with: sudo alpha-engine secrets"
    while true; do
        printf '  healthchecks.io address: '
        IFS= read -r -u 3 answer || answer=""
        answer=${answer//[[:space:]]/}
        [ -n "$answer" ] || return 0
        if [[ $answer =~ ^https://[A-Za-z0-9./_-]+$ ]]; then
            HEALTHCHECK_URL=${answer%/}
            return
        fi
        note "It should start with https:// - try again, or press Enter to skip."
    done
}

ask_token
ask_chat
ask_monitor
save
for attempt in 1 2 3; do
    if as_model notify "Alpha Engine is connected to this chat from your Oracle computer."; then
        note "I sent a test message. Please check that you see it in Telegram."
        exit 0
    fi
    [ "$attempt" -lt 3 ] || break
    note "Telegram did not accept those details. Let us try once more."
    ask_token
    ask_chat
    save
done
stop "Telegram still refuses. Your details are saved; fix them later with: sudo alpha-engine secrets"
