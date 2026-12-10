# TCP protokolini haqiqiy AI va tashqi ulanishlarsiz mahalliy tekshiradi.
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import threading
import unittest
import zlib

from servers import smoke_server as server

ROOT = Path(__file__).resolve().parents[1]


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


PNG = (b'\x89PNG\r\n\x1a\n'
       + png_chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
       + png_chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00'))
       + png_chunk(b'IEND', b''))


def request(**changes):
    value = dict(kind='fire', uid='uid-1', fname='sinov_한_$$$$$.png',
                 camera_index=2, lane_index=3, keep_alive=False, content=list(PNG))
    value.update(changes)
    return value


def frame(value):
    payload = json.dumps(value, ensure_ascii=False).replace('$', '\\u0024').encode()
    return server.START + payload + server.END


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = server.SmokeServer(('127.0.0.1', 0), request_timeout=0.3)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def connect(self):
        connection = socket.create_connection(self.server.server_address, timeout=3)
        self.addCleanup(connection.close)
        return connection

    # Bitta o'qishda bir nechta javob kelsa, ortiqcha baytlar yo'qolmasin.
    def receive(self, connection, buffer=b''):
        while server.END not in buffer:
            chunk = connection.recv(65536)
            self.assertTrue(chunk, 'Connection closed before response')
            buffer += chunk
        payload, remaining = buffer.split(server.END, 1)
        self.assertTrue(payload.startswith(server.START))
        return json.loads(payload[len(server.START):]), remaining

    def test_fragmented_utf8_and_identity(self):
        connection = self.connect()
        value = request(kind='smoke')
        encoded = frame(value)
        for byte in encoded:
            connection.sendall(bytes([byte]))
        response, _ = self.receive(connection)
        self.assertTrue(response['ok'])
        for key in ('uid', 'fname', 'camera_index', 'lane_index'):
            self.assertEqual(response[key], value[key])
        self.assertEqual((response['width'], response['height']), (1, 1))
        self.assertEqual(response['model'], 'mock')
        self.assertEqual(response['result'], 'mock_no_inference')
        self.assertFalse(response['fire'])
        self.assertFalse(response['smoke'])
        self.assertEqual(response['detections'], [])
        self.assertEqual(connection.recv(1), b'')

    def test_coalesced_keep_alive(self):
        connection = self.connect()
        connection.sendall(frame(request(keep_alive=True)) + frame(request(uid='uid-2')))
        first, remaining = self.receive(connection)
        second, _ = self.receive(connection, remaining)
        self.assertEqual((first['uid'], second['uid']), ('uid-1', 'uid-2'))
        self.assertTrue(first['ok'] and second['ok'])
        self.assertEqual(connection.recv(1), b'')

    def test_invalid_requests(self):
        cases = [[], request(kind='lpr'), request(content=[]), request(content=[True]),
                 request(content=[256]), request(content=[1.5]), request(content=list(b'bad')),
                 request(keep_alive='yes'), request(camera_index=True), request(uid=''),
                 request(content=list(PNG[:-1])), request(content=[0] * (server.MAX_IMAGE_BYTES + 1))]
        for value in cases:
            with self.subTest(value_type=type(value).__name__):
                connection = self.connect()
                connection.sendall(frame(value))
                response, _ = self.receive(connection)
                self.assertFalse(response['ok'])
                self.assertEqual(response['model'], 'mock')
                self.assertIn('error', response)
                if isinstance(value, dict):
                    self.assertEqual(response['uid'], value['uid'])
                self.assertEqual(connection.recv(1), b'')

    def test_malformed_frames(self):
        for payload in (b'garbage', b'#####{bad}$$$$$', b'#####\xff$$$$$',
                        b'#####NaN$$$$$', b'#####' + b'[' * 2000 + b'$$$$$'):
            with self.subTest(payload=payload[:20]):
                connection = self.connect()
                connection.sendall(payload)
                response, _ = self.receive(connection)
                self.assertFalse(response['ok'])
                self.assertEqual(connection.recv(1), b'')

    def test_timeout_and_incomplete_frame(self):
        for partial, half_close in ((b'', False), (b'#####{', False), (b'#####{', True)):
            connection = self.connect()
            if partial:
                connection.sendall(partial)
            if half_close:
                connection.shutdown(socket.SHUT_WR)
            response, _ = self.receive(connection)
            self.assertFalse(response['ok'])
            self.assertEqual(response['error'], 'Incomplete frame' if half_close else 'Connection timed out')

    def test_frame_limit(self):
        connection = self.connect()
        # Chegara sinovi kichik limit bilan bajariladi; katta xotira talab qilmaydi.
        from unittest.mock import patch
        with patch.object(server, 'MAX_FRAME_BYTES', 100):
            connection.sendall(b'#####' + b' ' * 101)
            response, _ = self.receive(connection)
            self.assertEqual(response['error'], 'Frame too large')

    def test_png_corruption(self):
        corrupt = bytearray(PNG)
        corrupt[20] ^= 1
        with self.assertRaises(ValueError):
            server.image_dimensions(bytes(corrupt))

    @unittest.skipUnless(shutil.which('node'), 'Node.js is unavailable')
    def test_existing_node_client_sequential_jpeg(self):
        sample = ROOT / 'samples/101.jpg'
        if not sample.exists():
            self.skipTest('Local company sample is unavailable')
        # Asl client faqat loopback manziliga ulanadi va ikkita rasm yuboradi.
        result = subprocess.run(
            ['node', str(ROOT / 'client/odette_fire_server.js'),
             str(self.server.server_address[1]), '127.0.0.1', str(sample), str(sample)],
            capture_output=True, text=True, timeout=15, cwd=ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        decoder = json.JSONDecoder()
        output = result.stdout.strip()
        responses = []
        while output:
            value, end = decoder.raw_decode(output)
            responses.append(value)
            output = output[end:].lstrip()
        self.assertEqual(len(responses), 2)
        self.assertNotEqual(responses[0]['uid'], responses[1]['uid'])
        for response in responses:
            self.assertTrue(response['ok'])
            self.assertEqual(response['model'], 'mock')
            self.assertEqual((response['width'], response['height']), (1920, 1080))
            self.assertEqual(response['fname'], '101.jpg')


if __name__ == '__main__':
    unittest.main()
