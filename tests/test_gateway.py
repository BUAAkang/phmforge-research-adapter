"""Gateway behaviour against a scripted provider: a departed client releases its
concurrency slot and excluded wait, an interrupted stream ends with the
protocol's error frame, and the normal paths are unchanged."""
import http.server
import json
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from phmforge_bench import gateway


FRAME_CREATED = b'data: {"type":"response.created","response":{"model":"deepseek-flash"}}\n\n'
FRAME_DONE = (b'data: {"type":"response.completed","response":{"model":"deepseek-flash",'
              b'"usage":{"input_tokens":100,"output_tokens":20}}}\n\n')
ERROR_FRAME = (b'\nevent: error\ndata: {"type": "error", "error": {"type": "server_error", "code": "server_error", '
               b'"message": "Model provider stream interrupted; see private transport receipt"}}\n\n')


def self_signed(folder):
    cert, key = folder/'cert.pem', folder/'key.pem'
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '2',
                    '-subj', '/CN=127.0.0.1', '-addext', 'subjectAltName=IP:127.0.0.1',
                    '-keyout', str(key), '-out', str(cert)], check=True, capture_output=True)
    return cert, key


class Provider(http.server.ThreadingHTTPServer):
    """HTTPS stand-in for the model provider; one scripted step per request."""
    daemon_threads = True

    def __init__(self, cert, key):
        self.script, self.gates, self.received = [], {}, threading.Semaphore(0)
        super().__init__(('127.0.0.1', 0), Provider.Handler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        self.socket = context.wrap_socket(self.socket, server_side=True)

    def gate(self, name):
        return self.gates.setdefault(name, threading.Event())

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length', '0')))
            step = self.server.script.pop(0)
            self.server.received.release()
            head = b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n'
            try:
                if step == 'http-500':
                    self.wfile.write(b'HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n')
                elif step == 'stall-first':
                    self.server.gate('first').wait(30)      # nothing, not even headers
                    self.wfile.write(head + FRAME_CREATED + FRAME_DONE)
                elif step == 'stall-mid':
                    self.wfile.write(head + FRAME_CREATED)
                    self.wfile.flush()
                    self.server.gate('mid').wait(30)         # the stream goes silent
                    self.wfile.write(FRAME_DONE)
                else:
                    self.wfile.write(head + FRAME_CREATED + FRAME_DONE)
                self.wfile.flush()
            except OSError:
                pass           # the gateway closed a stream nobody reads any more


@unittest.skipUnless(shutil.which('openssl'), 'openssl is required to mint the test provider certificate')
class GatewayCase(unittest.TestCase):
    """One gateway (in a thread) per test, max_inflight=1, a scripted provider."""
    UPSTREAM_TIMEOUT = 10.0

    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix='phmgw-'))     # short: Unix socket path limit
        self.run, self.socket_path = self.base/'run', self.base/'model.sock'
        self.run.mkdir()
        cert, key = self_signed(self.base)
        self.provider = Provider(cert, key)
        threading.Thread(target=self.provider.serve_forever, daemon=True).start()
        (self.run/'MODEL_GATEWAY_CONFIG.json').write_text(json.dumps(dict(
            routes=[dict(job='agent', socket=str(self.socket_path))],
            base_url=f'https://127.0.0.1:{self.provider.server_address[1]}',
            max_requests=100, max_input_tokens=10**9, max_output_tokens=10**9,
            max_output_per_request=16384, max_inflight=1, concurrent_queue_seconds=2)))
        stack = self.enterContext(ExitStack())
        stack.enter_context(mock.patch.dict(os.environ, {
            'DEEPSEEK_API_KEY': 'unit-test-provider-key', 'SSL_CERT_FILE': str(cert)}))
        stack.enter_context(mock.patch.object(gateway.run_config, 'GATEWAY_UPSTREAM_TIMEOUT', self.UPSTREAM_TIMEOUT))
        self.thread = threading.Thread(target=gateway.gateway, args=(self.run,), daemon=True)
        self.thread.start()
        self.until(lambda: (self.run/'MODEL_GATEWAY_READY.json').exists(), 'gateway never became ready')

    def tearDown(self):
        (self.run/'MODEL_GATEWAY_STOP').touch()
        self.thread.join(15)
        self.provider.shutdown()
        self.provider.server_close()
        shutil.rmtree(self.base, ignore_errors=True)

    @property
    def agent(self):
        return self.run/'model_gateway'/'agent'

    def state(self):
        return json.loads((self.agent/'status.json').read_text())

    def receipt(self, serial):
        return json.loads((self.agent/f'{serial:03d}_receipt.json').read_text())

    def until(self, condition, message, timeout=15):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline or not self.thread.is_alive():
                self.fail(message)
            time.sleep(.05)

    def send(self):
        """One POST as the in-sandbox relay would write it; the caller owns the socket."""
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(15)
        client.connect(str(self.socket_path))
        raw = json.dumps({'model': 'deepseek-flash', 'input': 'x', 'stream': True}).encode()
        client.sendall(b'POST /v1/responses HTTP/1.1\r\nHost: relay\r\nContent-Type: application/json\r\n'
                       b'Content-Length: ' + str(len(raw)).encode() + b'\r\n\r\n' + raw)
        return client

    def read(self, client):
        parts = []
        while chunk := client.recv(65536):
            parts.append(chunk)
        return b''.join(parts)


class NormalPaths(GatewayCase):
    def test_a_normal_stream_is_forwarded_verbatim_and_accounted(self):
        self.provider.script = ['ok']
        reply = self.read(self.send())
        self.assertTrue(reply.startswith(b'HTTP/1.0 200'), reply[:80])
        self.assertEqual(reply.split(b'\r\n\r\n', 1)[1], FRAME_CREATED + FRAME_DONE)
        state = self.state()
        self.assertEqual((state['requests'], state['input_tokens'], state['output_tokens'], state['peak_inflight'],
                          state['inflight_count']), (1, 100, 20, 1, 0))
        self.assertFalse((self.agent/'001_abandoned.json').exists())

    def test_a_provider_failure_before_headers_is_still_a_502(self):
        self.provider.script = ['http-500']
        reply = self.read(self.send())
        self.assertTrue(reply.startswith(b'HTTP/1.0 502'), reply[:80])
        self.assertEqual(json.loads(reply.split(b'\r\n\r\n', 1)[1])['error']['message'],
                         'Model provider request failed; see private transport receipt')
        self.assertEqual(self.state()['inflight_count'], 0)


class ClientDeparts(GatewayCase):
    def test_departure_while_waiting_for_the_first_byte_frees_the_slot(self):
        self.provider.script = ['stall-first', 'ok']
        first = self.send()
        self.assertTrue(self.provider.received.acquire(timeout=15))
        time.sleep(1.2)                                    # the client sits out a provider stall
        waited = self.state()['response_wait_seconds'] + 1.2
        first.close()                                      # the agent gave up; the relay hung up

        self.until(lambda: self.state()['inflight_count'] == 0, 'departed request kept its slot')
        state = self.state()
        self.assertEqual((state['pending_wait_starts'], state['reserved_output_tokens']), ([], 0))
        # The wait the client really sat out stays credited; the abandoned one stops.
        self.assertLess(abs(state['response_wait_seconds'] - waited), 1.0)
        self.assertTrue(json.loads((self.agent/'001_abandoned.json').read_text())['slot_released'])

        # The client's own retry is admitted at once: no 409 with max_inflight=1.
        second = self.send()
        reply = self.read(second)
        second.close()
        self.assertTrue(reply.startswith(b'HTTP/1.0 200'), reply[:80])
        self.assertIn(FRAME_DONE, reply)

        # The provider's late answer for the departed request is still accounted,
        # and the part of the stall nobody waited through is not credited.
        time.sleep(2.0)
        self.provider.gate('first').set()
        self.until(lambda: (self.agent/'001_receipt.json').exists(), 'late provider answer never booked')
        receipt = self.receipt(1)
        self.assertEqual((receipt['client_disconnected'], receipt['usage']['input_tokens']), (True, 100), receipt)
        state = self.state()
        self.assertEqual((state['inflight_count'], state['input_tokens'], state['output_tokens']), (0, 200, 40))
        self.assertLess(state['response_wait_seconds'], waited + 1.0)

    def test_departure_during_a_silent_stream_frees_the_slot(self):
        self.provider.script = ['stall-mid', 'ok']
        first = self.send()
        head = b''
        while FRAME_CREATED not in head:
            head += first.recv(65536)
        self.assertEqual(self.state()['inflight_count'], 1)
        first.close()
        self.until(lambda: self.state()['inflight_count'] == 0, 'departed stream kept its slot')
        self.provider.gate('mid').set()

        second = self.send()
        reply = self.read(second)
        second.close()
        self.assertIn(FRAME_DONE, reply)
        self.until(lambda: (self.agent/'001_receipt.json').exists(), 'abandoned stream never finished')
        self.assertEqual(self.receipt(1)['usage']['input_tokens'], 100)
        self.assertEqual(self.state()['inflight_count'], 0)

    def test_an_unwritable_audit_marker_does_not_block_the_release(self):
        self.provider.script = ['stall-first', 'ok']
        (self.agent/'001_abandoned.json').mkdir()            # the marker's path is taken: writing it must fail
        first = self.send()
        self.assertTrue(self.provider.received.acquire(timeout=15))
        first.close()
        self.until(lambda: self.state()['inflight_count'] == 0, 'a failed marker write kept the slot')
        second = self.send()
        reply = self.read(second)
        second.close()
        self.assertTrue(reply.startswith(b'HTTP/1.0 200'), reply[:80])
        self.provider.gate('first').set()
        self.until(lambda: (self.agent/'001_receipt.json').exists(), 'late provider answer never booked')
        self.assertEqual((self.receipt(1)['client_disconnected'], self.state()['inflight_count']), (True, 0))


class StreamInterrupted(GatewayCase):
    UPSTREAM_TIMEOUT = 2.0

    def test_an_interrupted_provider_stream_ends_with_the_error_frame(self):
        self.provider.script = ['stall-mid']
        reply = self.read(self.send())
        # What was forwarded stays intact; the failure rides the protocol's own frame.
        self.assertTrue(reply.startswith(b'HTTP/1.0 200'), reply[:80])
        self.assertTrue(reply.endswith(ERROR_FRAME), reply[-300:])
        self.assertIn(FRAME_CREATED, reply)
        self.assertNotIn(FRAME_DONE, reply)
        self.assertEqual(self.receipt(1)['error_type'], 'TimeoutError')
        state = self.state()
        self.assertEqual((state['inflight_count'], state['output_tokens']), (0, 0))


if __name__ == '__main__':
    unittest.main()
