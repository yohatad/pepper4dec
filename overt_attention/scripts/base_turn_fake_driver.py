#!/usr/bin/env python3
"""
base_turn_fake_driver.py: try turning the body towards a visitor, without the robot.

Starts the real overt_attention node with its own configuration and plays
naoqi_driver and face_detection for it: a simulated head that moves to the
/joint_angles commands, a body that turns with /cmd_vel, and a visitor whose
face is published where the simulated camera sees it (delayed, noisy and with
dropouts). Each scenario is checked; the exit code is 1 if one fails.

It runs on its own ROS domain, on this machine only, so a robot that is
running meanwhile is neither heard nor moved.

Usage:
    python3 base_turn_fake_driver.py [--csv FILE] [scenario ...]
"""

import argparse
import collections
import csv
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Before rclpy: never the robot's domain or network interface.
os.environ['ROS_DOMAIN_ID'] = '91'
if 'cyclonedds' in os.environ.get('RMW_IMPLEMENTATION', ''):
    os.environ['CYCLONEDDS_URI'] = (
        '<CycloneDDS><Domain Id="any"><General><Interfaces><NetworkInterface name="lo"/>'
        '</Interfaces><AllowMulticast>false</AllowMulticast></General><Discovery>'
        '<ParticipantIndex>auto</ParticipantIndex><Peers><Peer address="localhost"/></Peers>'
        '</Discovery></Domain></CycloneDDS>')
else:
    os.environ['ROS_LOCALHOST_ONLY'] = '1'

from action_msgs.msg import GoalStatus, GoalStatusArray  # noqa: E402
from ament_index_python.packages import get_package_prefix  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from dec_interfaces.msg import FaceDetection, PersonDetection  # noqa: E402
from geometry_msgs.msg import Point, Twist  # noqa: E402
from lifecycle_msgs.srv import ChangeState  # noqa: E402
from naoqi_bridge_msgs.msg import JointAnglesWithSpeed  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile  # noqa: E402
from sensor_msgs.msg import CameraInfo, JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402

FX, CX, CY = 525.0, 319.5, 239.5
DT = 0.02
FACE_PITCH = -0.25                 # rad, up: an adult at 1.2 m
FACE_WIDTH_PX = 135.0
CAMERA_DELAY_S = 0.12
BASE_DELAY_S = 0.15                # ALMotion's
WATCHDOG_S = 0.5                   # naoqi_driver's cmd_vel_timeout
MAX_HEAD = (0.73, 0.37)            # rad/s at speed 0.1: yaw, pitch
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def towards(value, goal, step):
    """Move value to goal by at most step."""
    return value + max(-step, min(step, goal - value))


class FakeDriver(Node):
    """Pepper's head, wheels, odometry and camera, and one visitor."""

    def __init__(self):
        """Create the driver's and the detectors' topics."""
        super().__init__('fake_naoqi_driver')
        self.rng = random.Random(1)
        self.joints = self.create_publisher(JointState, '/joint_states', 10)
        self.odom = self.create_publisher(Odometry, '/pepper_odom', 10)
        self.info = self.create_publisher(
            CameraInfo, '/pepper/front/camera_info', qos_profile_sensor_data)
        self.faces = self.create_publisher(FaceDetection, '/face_detection/data', 10)
        self.persons = self.create_publisher(PersonDetection, '/person_detection/data', 10)
        self.busy = self.create_publisher(Bool, '/gesture_execution/head_busy', LATCHED)
        self.nav = self.create_publisher(
            GoalStatusArray, '/navigate_to_pose/_action/status', LATCHED)
        self.joystick = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(JointAnglesWithSpeed, '/joint_angles', self.on_head, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd_vel, 10)
        self.switch = self.create_client(SetBool, '/overt_attention/set_base_turn_enabled')
        self.change = self.create_client(ChangeState, '/overt_attention/change_state')
        self.reset()
        self.timer = self.create_timer(DT, self.tick)

    def reset(self):
        """Everything at zero; nobody there."""
        self.yaw = self.body = self.rate = 0.0
        self.pitch = -0.2
        self.head_goal = (0.0, -0.2)
        self.commands = collections.deque()
        self.velocity = 0.0
        self.last_cmd = 0.0
        self.body_only = False             # the visitor's face is not detected
        self.person = None                 # callable(t) -> odometry-frame angle or None
        self.poses = collections.deque(maxlen=20)
        self.t0 = time.monotonic()
        self.ticks = 0
        self.log = []                      # t, person, body, head, velocity, face seen
        self.head_cmds = []
        self.seen = False

    def on_head(self, msg):
        goal = dict(zip(msg.joint_names, msg.joint_angles))
        self.head_goal = (goal['HeadYaw'], goal['HeadPitch'])
        self.head_cmds.append((time.monotonic() - self.t0, goal['HeadYaw']))

    def on_cmd_vel(self, msg):
        self.commands.append((time.monotonic() + BASE_DELAY_S, msg.angular.z))
        self.last_cmd = time.monotonic()

    def tick(self):
        """One 50 Hz step: move, then publish what the robot would."""
        now = time.monotonic()
        t = now - self.t0
        while self.commands and self.commands[0][0] <= now:
            self.velocity = self.commands.popleft()[1]
        if now - self.last_cmd > WATCHDOG_S:
            self.velocity = 0.0
        self.rate = towards(self.rate, self.velocity, 1.5 * DT)
        self.body += self.rate * DT
        self.yaw = towards(self.yaw, self.head_goal[0], MAX_HEAD[0] * DT)
        self.pitch = towards(self.pitch, self.head_goal[1], MAX_HEAD[1] * DT)

        stamp = self.get_clock().now().to_msg()
        js = JointState(name=['HeadYaw', 'HeadPitch'], position=[self.yaw, self.pitch])
        js.header.stamp = stamp
        self.joints.publish(js)
        od = Odometry()
        od.header.stamp = stamp
        od.pose.pose.orientation.z = math.sin(self.body / 2)
        od.pose.pose.orientation.w = math.cos(self.body / 2)
        self.odom.publish(od)

        person = self.person(t) if self.person else None
        self.poses.append((now, self.body + self.yaw, self.pitch, person))
        self.ticks += 1
        if self.ticks % 3 == 0:
            self.camera(now)
        self.log.append((t, person, self.body, self.yaw, self.rate, self.seen))

    def camera(self, now):
        """Publish what the camera saw CAMERA_DELAY_S ago, at about 17 Hz."""
        ci = CameraInfo(width=640, height=480)
        ci.k = [FX, 0.0, CX, 0.0, FX, CY, 0.0, 0.0, 1.0]
        self.info.publish(ci)
        old = [p for p in self.poses if p[0] <= now - CAMERA_DELAY_S]
        msg = FaceDetection()
        self.seen = False
        if old and old[-1][3] is not None:
            _, heading, pitch, person = old[-1]
            a, b = person - heading, FACE_PITCH - pitch
            if abs(a) < 1.2 and abs(b) < 1.2:
                u = CX - FX * math.tan(a) + self.rng.gauss(0, 3)
                v = CY + FX * math.tan(b) + self.rng.gauss(0, 3)
                self.seen = 20 < u < 620 and 20 < v < 460
                if self.seen and self.body_only:
                    self.persons.publish(PersonDetection(
                        person_label_id=['1'], class_names=['person'], class_ids=[0],
                        confidences=[0.9], centroids=[Point(x=u, y=v + 120.0, z=0.0)],
                        width=[324.0], height=[340.0]))
                elif self.seen and self.rng.random() > 0.2:    # detector dropouts
                    msg.face_label_id = ['1']
                    msg.centroids = [Point(x=u, y=v, z=0.0)]
                    msg.width, msg.height = [FACE_WIDTH_PX], [FACE_WIDTH_PX]
                    msg.mutual_gaze = [True]
        self.faces.publish(msg)

    # ── driving the scenarios ───────────────────────────────────────────────

    def call(self, client, request):
        if not client.wait_for_service(10.0):
            raise RuntimeError('overt_attention does not answer')
        future = client.call_async(request)
        end = time.monotonic() + 10
        while not future.done() and time.monotonic() < end:
            time.sleep(0.02)
        return future.result()

    def lifecycle(self, *transitions):
        for i in transitions:
            request = ChangeState.Request()
            request.transition.id = i
            if not self.call(self.change, request).success:
                raise RuntimeError('lifecycle transition %d failed' % i)

    def navigating(self, active):
        status = GoalStatus.STATUS_EXECUTING if active else GoalStatus.STATUS_SUCCEEDED
        self.nav.publish(GoalStatusArray(status_list=[GoalStatus(status=status)]))

    def t(self):
        return time.monotonic() - self.t0

    def until(self, t):
        while self.t() < t:
            time.sleep(0.01)

    def turn_start(self, timeout=12.0):
        """Wait until the body turns; its time, or None."""
        while self.t() < timeout:
            if abs(self.rate) > 0.02:
                return self.t()
            time.sleep(0.01)
        return None

    def body_deg(self):
        return math.degrees(self.body)

    def moved(self):
        return max(abs(math.degrees(r[2])) for r in self.log)


def walk(to_deg, speed_deg=20.0):
    """Put a visitor in front who at 1 s walks to to_deg, and stays."""
    def at(t):
        return math.radians(math.copysign(
            min(max(0.0, t - 1.0) * speed_deg, abs(to_deg)), to_deg))
    return at


def to_the_side(d, deg):
    d.person = walk(deg)
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 9)
    side = 1.0 + abs(deg) / 20.0
    during = [r for r in d.log if start <= r[0] <= start + 6 and abs(r[4]) > 0.02]
    seen = sum(r[5] for r in during) / len(during)
    head = math.degrees(max((abs(r[3]) for r in d.log)))
    end_head = math.degrees(d.yaw)
    off = deg - d.body_deg()
    reversals = sum(a[4] * b[4] < 0 for a, b in zip(during, during[1:]))
    ok = (abs(off) < 12 and abs(end_head) < 15 and head < 62 and seen > 0.95 and
          reversals == 0 and d.rate == 0.0)
    return ok, ('turned %.1f s after arriving; body %.0f deg, visitor %.0f deg; head at most '
                '%.0f, %.0f at the end; visitor in view %.0f%% of the turn' % (
                    start - side, d.body_deg(), deg, head, end_head, 100 * seen))


def visitor_left(d):
    return to_the_side(d, 70)


def visitor_right(d):
    return to_the_side(d, -70)


def visitor_far(d):
    return to_the_side(d, 85)


def visitor_no_face(d):
    """Detect only the visitor's body."""
    d.body_only = True
    return to_the_side(d, 60)


def small_angle(d):
    d.person = walk(33)
    d.until(10)
    return d.moved() < 0.5 and abs(math.degrees(d.yaw) - 33) < 6, \
        'body moved %.1f deg, head %.0f deg' % (d.moved(), math.degrees(d.yaw))


def walks_past(d):
    """From the front to 75 deg and back, beyond 40 deg for 2 s."""
    d.person = lambda t: math.radians(max(0.0, 75 - abs(t - 3.2) * 35))
    d.until(10)
    return d.moved() < 0.5, 'body moved %.1f deg' % d.moved()


def comes_back(d):
    """Walk back to where Pepper started out facing, mid-turn."""
    state = {}
    d.person = lambda t: (walk(70)(t) if 'back' not in state else
                          math.radians(max(5.0, 70 - (t - state['back']) * 35)))
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 1.0)
    state['back'] = d.t()
    d.until(start + 9)
    off = 5 - d.body_deg()
    # Within 40 deg the head is enough: the body need not go all the way back.
    return abs(off) < 40 and d.moved() < 50 and d.rate == 0.0, \
        'body went to %.0f deg, ended at %.0f deg; visitor at 5 deg' % (d.moved(), d.body_deg())


def leaves(d):
    """Walk out of the room mid-turn."""
    state = {}
    d.person = lambda t: None if 'gone' in state else walk(80)(t)
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 0.8)
    state['gone'] = d.t()
    d.until(start + 6)
    stopped = max((r[0] for r in d.log if abs(r[4]) > 0.02)) - state['gone']
    return stopped < 2.3, 'stopped %.1f s after losing the visitor, at %.0f deg' % (
        stopped, d.body_deg())


def gesture(d):
    """Nods for 2 s mid-turn (head_busy), then goes on."""
    d.person = walk(70)
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 1.2)
    d.busy.publish(Bool(data=True))
    a = d.t()
    d.until(a + 0.6)
    body, cmds = d.body_deg(), len(d.head_cmds)
    d.until(a + 2.0)
    still, quiet = abs(d.body_deg() - body), len(d.head_cmds) - cmds
    d.busy.publish(Bool(data=False))
    d.until(start + 12)
    return still < 0.5 and quiet == 0 and abs(70 - d.body_deg()) < 12, \
        'body moved %.1f deg and %d head commands during the nod; ended at %.0f deg' % (
            still, quiet, d.body_deg())


def navigation(d):
    """Nav2 has a goal all the time."""
    d.navigating(True)
    time.sleep(0.3)
    d.person = walk(70)
    d.until(11)
    d.navigating(False)
    return d.moved() < 0.5, 'body moved %.1f deg' % d.moved()


def navigation_starts(d):
    """Nav2 gets a goal mid-turn."""
    d.person = walk(70)
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 1.0)
    d.navigating(True)
    a = d.t()
    d.until(a + 5)
    d.navigating(False)
    stopped = max((r[0] for r in d.log if abs(r[4]) > 0.02)) - a
    return stopped < 0.7, 'stopped %.1f s after the goal' % stopped


def joystick(d):
    """Someone drives forward mid-turn."""
    d.person = walk(70)
    start = d.turn_start()
    if start is None:
        return False, 'never turned'
    d.until(start + 1.0)
    a = d.t()
    move = Twist()
    move.linear.x = 0.1
    while d.t() < a + 3:
        d.joystick.publish(move)
        time.sleep(0.1)
    stopped = max((r[0] for r in d.log if abs(r[4]) > 0.02)) - a
    return stopped < 0.7, 'stopped %.1f s after the joystick' % stopped


def switched_off(d):
    d.call(d.switch, SetBool.Request(data=False))
    d.person = walk(70)
    d.until(10)
    head = math.degrees(d.yaw)
    return d.moved() < 0.5 and abs(head - 70) < 8, 'body moved %.1f deg, head %.0f deg' % (
        d.moved(), head)


SCENARIOS = [visitor_left, visitor_right, visitor_far, visitor_no_face,
             small_angle, walks_past, comes_back,
             leaves, gesture, navigation, navigation_starts, joystick, switched_off]


def main():
    """Run the scenarios against a fresh activation of the node each."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('scenario', nargs='*')
    parser.add_argument('--csv', help='write every scenario\'s motion here')
    args = parser.parse_args()
    names = {f.__name__: f for f in SCENARIOS}
    unknown = [s for s in args.scenario if s not in names]
    if unknown:
        parser.error('no scenario %s; there are: %s' % (', '.join(unknown), ', '.join(names)))

    rclpy.init()
    d = FakeDriver()
    threading.Thread(target=rclpy.spin, args=(d,), daemon=True).start()
    time.sleep(2.0)
    if d.count_publishers('/joint_states') > 1:
        sys.exit('another driver is on this ROS domain; not starting')
    share = get_package_share_directory('overt_attention')
    # A node-named entry of the configuration beats -p: override in a second file.
    override = tempfile.NamedTemporaryFile('w', suffix='.yaml')
    override.write('overt_attention:\n  ros__parameters:\n    base_turn_enabled: true\n'
                   '    base_turn_cmd_vel_topic: "/cmd_vel"\n')
    override.flush()
    proc = subprocess.Popen(
        [os.path.join(get_package_prefix('overt_attention'), 'lib', 'overt_attention',
                      'overt_attention'),
         '--ros-args', '--params-file',
         os.path.join(share, 'config/overt_attention_configuration.yaml'),
         '--params-file', override.name],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    failed, rows = [], []
    try:
        d.lifecycle(1, 3)                    # configure, activate
        for f in SCENARIOS:
            if args.scenario and f.__name__ not in args.scenario:
                continue
            d.busy.publish(Bool(data=False))
            d.navigating(False)
            d.lifecycle(4, 2, 1, 3)          # deactivate, cleanup, configure, activate
            d.reset()
            time.sleep(0.5)
            if d.count_publishers('/cmd_vel') < 2:     # ours (the joystick) and the node's
                raise RuntimeError('overt_attention does not drive /cmd_vel')
            d.reset()
            ok, text = f(d)
            print('%-4s %-18s %s' % ('ok' if ok else 'FAIL', f.__name__, text), flush=True)
            if not ok:
                failed.append(f.__name__)
            rows += [(f.__name__,) + r for r in d.log]
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
    if args.csv:
        with open(args.csv, 'w', newline='') as out:
            w = csv.writer(out)
            w.writerow(['scenario', 't', 'person', 'body', 'head', 'rate', 'seen'])
            w.writerows(rows)
    print('%d failed' % len(failed) if failed else 'all passed')
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == '__main__':
    main()
