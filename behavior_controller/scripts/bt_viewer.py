#!/usr/bin/env python3
"""
Live, Groot2-style view of behavior_controller's tree in a browser (bt_viewer.py).

Free Groot2 monitors trees of up to 20 nodes; the tours have 118. This node
subscribes to what behavior_controller's TreeStatePublisher publishes and
serves a page that draws the tree as Groot2 does (boxes, colours by status),
updated live:

    ros2 run behavior_controller bt_viewer.py
    then open http://localhost:8070 (or http://<this machine>:8070)

Subscribes (std_msgs/String, JSON):
    /behavior_controller/tree (transient local): the tree structure.
    /behavior_controller/tree_status: status changes and snapshots.

Serves (plain HTTP, no extra packages):
    /          the viewer page (viewer/bt_viewer.html in the package share)
    /events    Server-Sent Events: the tree, then every status message

ROS parameters:
    port (int, default: 8070)
    host (string, default: "0.0.0.0"): "127.0.0.1" to allow this machine only.

Author: Yohannes Tadesse Haile
Affiliation: Carnegie Mellon University Africa
Email: yohatad123@gmail.com
Date: November 29, 2026
Version: v1.0

Copyright (C) 2025 Carnegie Mellon University Africa
This software is provided 'as-is' for research and educational purposes
within the DEC project.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import queue
import threading

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class Hub:
    """Latest tree and status, fanned out to every connected browser."""

    def __init__(self):
        """Start with no tree and no clients."""
        self.lock = threading.Lock()
        self.tree = None          # JSON string
        self.statuses = {}        # uid (str) -> status, for clients that join late
        self.clients = []         # one queue per open /events stream

    def set_tree(self, data):
        """Store a new tree (statuses restart) and send it to every client."""
        with self.lock:
            self.tree = data
            self.statuses = {}
        self.broadcast('tree', data)

    def update(self, data):
        """Apply a status message and forward it."""
        try:
            msg = json.loads(data)
        except ValueError:
            return
        with self.lock:
            if 'snapshot' in msg:
                self.statuses = dict(msg['snapshot'])
            for uid, status, _t in msg.get('changes', []):
                self.statuses[str(uid)] = status
        self.broadcast('status', data)

    def broadcast(self, event, data):
        """Queue an event for every client; drop clients that fell far behind."""
        with self.lock:
            for q in list(self.clients):
                try:
                    q.put_nowait((event, data))
                except queue.Full:
                    self.clients.remove(q)

    def join(self):
        """Register a client; it first gets the tree and the current statuses."""
        q = queue.Queue(maxsize=1000)
        with self.lock:
            if self.tree is not None:
                q.put_nowait(('tree', self.tree))
                q.put_nowait(('status', json.dumps({'snapshot': self.statuses})))
            self.clients.append(q)
        return q

    def leave(self, q):
        """Forget a client whose stream closed."""
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


def make_handler(hub, page_path):
    """Return an HTTP handler class serving the page and the event stream."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # quiet: one line per request is noise
            pass

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                with open(page_path, 'rb') as f:
                    body = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == '/events':
                self.stream_events()
            else:
                self.send_error(404)

        def stream_events(self):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            q = hub.join()
            try:
                while True:
                    try:
                        event, data = q.get(timeout=15)
                        payload = 'event: %s\ndata: %s\n\n' % (event, data)
                    except queue.Empty:
                        payload = ': keep-alive\n\n'
                    self.wfile.write(payload.encode('utf-8'))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.leave(q)

    return Handler


class BtViewer(Node):
    """Subscribes to the tree topics and serves the viewer page."""

    def __init__(self):
        """Subscribe and start the web server on its own thread."""
        super().__init__('bt_viewer')
        self.declare_parameter('port', 8070)
        self.declare_parameter('host', '0.0.0.0')
        port = int(self.get_parameter('port').value)
        host = str(self.get_parameter('host').value)
        self.hub = Hub()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, '/behavior_controller/tree',
                                 lambda m: self.on_tree(m.data), latched)
        self.create_subscription(String, '/behavior_controller/tree_status',
                                 lambda m: self.hub.update(m.data), 50)
        page = os.path.join(get_package_share_directory('behavior_controller'),
                            'viewer', 'bt_viewer.html')
        self.server = ThreadingHTTPServer((host, port), make_handler(self.hub, page))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.get_logger().info(
            'bt_viewer: open http://%s:%d in a browser' % (
                'localhost' if host in ('0.0.0.0', '127.0.0.1') else host, port))

    def on_tree(self, data):
        """Forward a newly built tree."""
        try:
            scenario = json.loads(data).get('scenario', '?')
        except ValueError:
            return
        self.get_logger().info('bt_viewer: tree of scenario %s received' % scenario)
        self.hub.set_tree(data)

    def destroy_node(self):
        """Stop the web server, then the node."""
        self.server.shutdown()
        super().destroy_node()


def main(args=None):
    """Spin BtViewer until shutdown."""
    rclpy.init(args=args)
    node = BtViewer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
