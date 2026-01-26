#!/usr/bin/env bash
set -e

# default
TELEOP=true
ENVS="base"

# parse options
while [[ $# -gt 0 ]]; do
  case "$1" in
    --teleop)
      TELEOP="$2"
      shift 2
      ;;
    --envs)
      ENVS="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"

# colors
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
BOLD="\033[1m"
NC="\033[0m"

log_run() {
  echo -e "${GREEN}${BOLD}▶ RUN${NC}   ${BLUE}$1${NC}"
}

log_err() {
  echo -e "${RED}${BOLD}✖ ERROR${NC} $1"
}

log_header() {
  echo -e "${YELLOW}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo -e "${YELLOW}${BOLD}▶ MODE : TELEOP=${TELEOP} / ENVS=${ENVS:-none}${NC}"
  echo -e "${YELLOW}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

log_header

if [[ "$TELEOP" == "false" ]]; then
  log_run "sim_launch.py"
  ( cd "$SCRIPTS_DIR" && python3 "sim_launch.py" )

elif [[ "$TELEOP" == "true" ]]; then
  case "$ENVS" in
    base)
      log_run "teleop_sim_base.py"
      ( cd "$SCRIPTS_DIR" && python3 "teleop_sim_base.py" )
      ;;
    home)
      log_run "teleop_sim_home.py"
      ( cd "$SCRIPTS_DIR" && python3 "teleop_sim_home.py" )
      ;;
    *)
      log_err "--envs must be 'base' or 'home' when teleop=true"
      exit 1
      ;;
  esac
else
  log_err "--teleop must be true or false"
  exit 1
fi