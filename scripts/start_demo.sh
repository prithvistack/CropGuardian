#!/bin/bash
# Starts the whole demo on http://localhost:8000. Ctrl-C stops everything.
#   bash scripts/start_demo.sh        cool, humid weather after rain (favours blight)
#   bash scripts/start_demo.sh dry    hot, dry weather during a heatwave
# Uses the real board if its port (7500) is already open, otherwise SIMULATED sensor
# readings. The 7-day sensor history behind the stress card is always demo data.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
case "${1:-humid}" in
  humid) scenario=rain;     sensors="--temperature 20 --humidity 90 --soil 65" ;;
  dry)   scenario=heatwave; sensors="--temperature 36 --humidity 30 --soil 22" ;;
  *) echo "Usage: $0 [humid|dry]"; exit 1 ;;
esac
if lsof -ti tcp:8000 -sTCP:LISTEN >/dev/null; then
  echo "Port 8000 is in use. Stop the other server first (lsof -ti tcp:8000 -sTCP:LISTEN | xargs kill)."; exit 1
fi
[ -f cropguardian/dist/index.html ] || (cd cropguardian && npm install && npm run build)
$PY scripts/seed_sensor_history.py --scenario "$scenario" >/dev/null
trap 'kill $(jobs -p) 2>/dev/null' EXIT
if lsof -ti tcp:7500 -sTCP:LISTEN >/dev/null; then
  echo "Sensors: port 7500 is open, using the connected board"
else
  echo "Sensors: no board found, using SIMULATED readings ($sensors)"
  $PY scripts/simulate_sensors.py $sensors &
  sleep 1
fi
echo "Open http://localhost:8000 (password: cropguardian2025)"
CROPGUARDIAN_SENSOR_DEMO=1 .venv/bin/uvicorn api.main:app --port 8000 --log-level warning &
wait $!
