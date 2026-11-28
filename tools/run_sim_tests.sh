#!/bin/sh
# Run the automatic simulator test for several controls and worlds (headless, Linux with xvfb).
# usage: sh tools/run_sim_tests.sh MINUTES "forest house" "brain shuffled reflex" [seed] [extra flyfly options] [port]
M=${1:-5}; WORLDS=${2:-forest}; CONTROLS=${3:-"brain shuffled reflex"}; SEED=${4:-0}; EXTRA=${5:-}; PORT=${6:-1234}
: "${WEBOTS_HOME:?set WEBOTS_HOME}"
for w in $WORLDS; do for c in $CONTROLS; do
  pkill -f "port=$PORT"; sleep 2; pkill -9 -f "port=$PORT"          # make sure no old copy holds the port
  while pgrep -f "port=$PORT" >/dev/null; do sleep 1; done
  xvfb-run -a -s "-screen 0 1280x1024x24" "$WEBOTS_HOME/webots" --port=$PORT --batch --mode=fast --no-rendering --minimize "webots/worlds/$w.wbt" >/dev/null 2>&1 &
  sleep 15
  echo "=== $w $c"
  WEBOTS_CONTROLLER_URL="ipc://$PORT/Mavic 2 PRO" uv run flyfly sim --test "$M" --headless --control "$c" --seed "$SEED" $EXTRA 2>&1 | grep -v UV_NATIVE
done; done
pkill -f "port=$PORT"
