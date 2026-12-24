"""Unit tests for bt_viewer.py's Hub: what each browser gets, and in what order."""

import importlib.util
import json
import os
import queue

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'bt_viewer', os.path.join(HERE, '..', 'scripts', 'bt_viewer.py'))
bt_viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bt_viewer)

TREE = json.dumps({'scenario': 'demo', 'root': {'uid': 1, 'children': []}})


def drain(q):
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def test_a_client_that_joins_late_gets_the_tree_and_current_statuses():
    hub = bt_viewer.Hub()
    hub.set_tree(TREE)
    hub.update(json.dumps({'changes': [[1, 'RUNNING', 1.0], [2, 'SUCCESS', 1.1]]}))
    events = drain(hub.join())
    assert events[0] == ('tree', TREE)
    assert events[1][0] == 'status'
    assert json.loads(events[1][1])['snapshot'] == {'1': 'RUNNING', '2': 'SUCCESS'}


def test_connected_clients_get_every_status_message():
    hub = bt_viewer.Hub()
    q = hub.join()
    hub.set_tree(TREE)
    hub.update(json.dumps({'changes': [[1, 'RUNNING', 1.0]]}))
    events = drain(q)
    assert [e for e, _ in events] == ['tree', 'status']


def test_a_snapshot_replaces_the_statuses():
    hub = bt_viewer.Hub()
    hub.set_tree(TREE)
    hub.update(json.dumps({'changes': [[1, 'RUNNING', 1.0]]}))
    hub.update(json.dumps({'snapshot': {'1': 'IDLE'}}))
    assert hub.statuses == {'1': 'IDLE'}


def test_a_new_tree_forgets_the_old_statuses():
    hub = bt_viewer.Hub()
    hub.set_tree(TREE)
    hub.update(json.dumps({'changes': [[1, 'RUNNING', 1.0]]}))
    hub.set_tree(TREE)
    assert hub.statuses == {}


def test_bad_json_is_ignored():
    hub = bt_viewer.Hub()
    hub.update('not json')
    assert hub.statuses == {}


def test_a_client_that_stops_reading_is_dropped():
    hub = bt_viewer.Hub()
    q = hub.join()
    for i in range(1001):
        hub.update(json.dumps({'changes': [[1, 'RUNNING', float(i)]]}))
    assert q not in hub.clients


@pytest.mark.parametrize('path', ['/', '/index.html'])
def test_the_page_is_served(tmp_path, path):
    import http.client
    import threading
    page = tmp_path / 'page.html'
    page.write_text('<html>ok</html>')
    server = bt_viewer.ThreadingHTTPServer(
        ('127.0.0.1', 0), bt_viewer.make_handler(bt_viewer.Hub(), str(page)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=5)
        conn.request('GET', path)
        resp = conn.getresponse()
        assert resp.status == 200 and resp.read() == b'<html>ok</html>'
    finally:
        server.shutdown()
