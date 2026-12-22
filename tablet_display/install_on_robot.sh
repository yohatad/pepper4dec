#!/usr/bin/env bash
# Copies the tablet page to Pepper, where its web server serves it to the
# tablet at http://198.18.0.1/apps/pepper4dec-tablet/ (Pepper's internal
# network: the tablet reaches the head at 198.18.0.1).
#
# Usage: ./install_on_robot.sh <robot-ip>
# Asks for the nao user's password (twice: ssh, then scp).
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <robot-ip>" >&2
  exit 1
fi
ROBOT="$1"
APP=pepper4dec-tablet
DEST=/home/nao/.local/share/PackageManager/apps/$APP
HERE="$(cd "$(dirname "$0")" && pwd)"

ssh "nao@$ROBOT" "mkdir -p $DEST/html && rm -rf $DEST/html/*"
scp -r "$HERE/manifest.xml" "$HERE/html" "nao@$ROBOT:$DEST/"

echo "Installed. naoqi_driver shows it at start with"
echo "  tablet_url: http://198.18.0.1/apps/$APP/"
echo "or now:"
echo "  ros2 service call /naoqi_driver/tablet/show_page naoqi_bridge_msgs/srv/SetString \"{data: 'http://198.18.0.1/apps/$APP/'}\""
