# Rasmlarni TCP orqali qabul qiladi; haqiqiy smoke inference va aniq belgilangan mock rejimini qo'llaydi.
import argparse
import json
import logging
from pathlib import Path
import socket
import socketserver
import struct
import zlib

START = b'#####'
END = b'$$$$$'
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_FRAME_BYTES = MAX_IMAGE_BYTES * 4 + 65536
MAX_PIXELS = 40_000_000


# PNG bloklari va JPEG segmentlarini tekshiradi; piksel dekoderi ishlatilmaydi.
def image_dimensions(image):
    if image.startswith(b'\x89PNG\r\n\x1a\n'):
        offset = 8
        dimensions = None
        has_data = False
        while offset + 12 <= len(image):
            length = int.from_bytes(image[offset:offset + 4], 'big')
            kind = image[offset + 4:offset + 8]
            end = offset + 12 + length
            if end > len(image):
                break
            data = image[offset + 8:end - 4]
            crc = int.from_bytes(image[end - 4:end], 'big')
            if zlib.crc32(kind + data) != crc:
                raise ValueError('Invalid PNG checksum')
            if offset == 8:
                if kind != b'IHDR' or length != 13:
                    raise ValueError('Invalid PNG header')
                dimensions = struct.unpack('>II', data[:8])
                depth, color, compression, filtering, interlace = data[8:]
                depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
                if depth not in depths.get(color, ()) or compression or filtering or interlace > 1:
                    raise ValueError('Invalid PNG image format')
            elif kind == b'IHDR':
                raise ValueError('Duplicate PNG header')
            has_data |= kind == b'IDAT' and length > 0
            if kind == b'IEND':
                if length or end != len(image) or not has_data:
                    break
                return validate_dimensions(dimensions)
            offset = end
    elif image.startswith(b'\xff\xd8'):
        offset = 2
        dimensions = None
        has_scan = False
        while offset < len(image):
            if image[offset] != 255:
                break
            while offset < len(image) and image[offset] == 255:
                offset += 1
            if offset == len(image):
                break
            marker = image[offset]
            offset += 1
            if marker == 0xD9:
                if dimensions and has_scan and offset == len(image):
                    return validate_dimensions(dimensions)
                break
            if marker in (0, 0xD8) or 0xD0 <= marker <= 0xD7:
                break
            if offset + 2 > len(image):
                break
            length = int.from_bytes(image[offset:offset + 2], 'big')
            if length < 2 or offset + length > len(image):
                break
            if marker in (0xC0, 0xC1, 0xC2):
                if length < 8:
                    break
                height, width = struct.unpack('>HH', image[offset + 3:offset + 7])
                components = image[offset + 7]
                if not components or length != 8 + 3 * components:
                    break
                dimensions = (width, height)
            offset += length
            if marker == 0xDA:
                has_scan = True
                # Siqilgan oqimdagi escaped bayt va restart belgilarini o'tkazadi.
                while offset < len(image):
                    offset = image.find(b'\xff', offset)
                    if offset < 0 or offset + 1 >= len(image):
                        raise ValueError('Truncated JPEG scan')
                    if image[offset + 1] == 0 or 0xD0 <= image[offset + 1] <= 0xD7:
                        offset += 2
                    else:
                        break
    raise ValueError('Expected a structurally valid JPEG or PNG image')


def validate_dimensions(dimensions):
    width, height = dimensions
    if not width or not height or width * height > MAX_PIXELS:
        raise ValueError('Invalid or excessive image dimensions')
    return width, height


# Xato javoblarda ham mavjud so'rov identifikatorlarini saqlaydi.
def response_base(request):
    request = request if isinstance(request, dict) else {}
    return {
        'ok': False,
        **{key: request.get(key) for key in ('uid', 'fname', 'camera_index', 'lane_index')},
        'result': 'mock_no_inference',
        'fire': False,
        'smoke': False,
        'width': None,
        'height': None,
        'model': 'mock',
        'detections': [],
    }


# So'rovni tekshiradi va mavjud bo'lsa haqiqiy detector natijasini protokolga mos qaytaradi.
def process_request(request, detector=None):
    response = response_base(request)
    if detector is not None:
        response.update(model=detector.model_name, result='request_error')
    try:
        if not isinstance(request, dict):
            raise ValueError('Expected a JSON object')
        for key in ('uid', 'fname'):
            if not isinstance(request.get(key), str) or not 1 <= len(request[key]) <= 1024:
                raise ValueError(f'Invalid {key}')
        for key in ('camera_index', 'lane_index'):
            if type(request.get(key)) is not int or request[key] < 0:
                raise ValueError(f'Invalid {key}')
        if request.get('kind') not in ('fire', 'smoke'):
            raise ValueError('Expected kind fire or smoke')
        if type(request.get('keep_alive', False)) is not bool:
            raise ValueError('Invalid keep_alive')
        content = request.get('content')
        if not isinstance(content, list) or not 1 <= len(content) <= MAX_IMAGE_BYTES:
            raise ValueError('Expected an image byte array of 1 byte to 2 MiB')
        if any(type(value) is not int or not 0 <= value <= 255 for value in content):
            raise ValueError('Image bytes must be integers from 0 to 255')
        image = bytes(content)
        width, height = image_dimensions(image)
        response.update(ok=True, width=width, height=height)
        if detector is not None:
            inference = detector.detect(image)
            response.update(inference)
            response.update(smoke=bool(inference['detections']), fire=False,
                            result='smoke_detected' if inference['detections'] else 'no_smoke_detected')
    except ValueError as error:
        response.update(ok=False, result='request_error' if detector else 'mock_request_error', error=str(error))
    except (RuntimeError, OSError):
        logging.exception('Smoke inference or annotation failed')
        response.update(ok=False, result='inference_error', error='Inference or annotation failed')
    return response


def reject_constant(value):
    raise ValueError('Invalid JSON constant')


class SmokeRequestHandler(socketserver.BaseRequestHandler):
    # Bayt buferi UTF-8 belgilar va TCP frame chegaralari bo'linishini saqlaydi.
    def handle(self):
        self.request.settimeout(self.server.request_timeout)
        buffer = bytearray()
        try:
            while True:
                chunk = self.request.recv(65536)
                if not chunk:
                    if buffer:
                        self.send_error('Incomplete frame')
                    return
                buffer.extend(chunk)
                while buffer:
                    if not START.startswith(buffer[:len(START)]):
                        self.send_error('Expected frame start')
                        return
                    end = buffer.find(END, len(START))
                    if end < 0:
                        if len(buffer) > MAX_FRAME_BYTES:
                            self.send_error('Frame too large')
                            return
                        break
                    if end + len(END) > MAX_FRAME_BYTES:
                        self.send_error('Frame too large')
                        return
                    payload = bytes(buffer[len(START):end])
                    del buffer[:end + len(END)]
                    try:
                        request = json.loads(payload.decode('utf-8'), parse_constant=reject_constant)
                    except (ValueError, RecursionError):
                        self.send_error('Invalid UTF-8 JSON')
                        return
                    response = process_request(request, self.server.detector)
                    self.send_response(response)
                    if not response['ok'] or not request.get('keep_alive', False):
                        return
        except socket.timeout:
            self.send_error('Connection timed out')
        except OSError:
            return

    def send_error(self, message):
        response = response_base(None)
        detector = self.server.detector
        response.update(result='request_error' if detector else 'mock_request_error', error=message)
        if detector:
            response['model'] = detector.model_name
        try:
            self.send_response(response)
        except OSError:
            pass

    def send_response(self, response):
        payload = json.dumps(response, ensure_ascii=True, separators=(',', ':')).replace('$', '\\u0024')
        self.request.sendall(START + payload.encode('utf-8') + END)


class SmokeServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, request_timeout=45, detector=None):
        if request_timeout <= 0:
            raise ValueError('Timeout must be positive')
        self.request_timeout = request_timeout
        self.detector = detector
        super().__init__(address, SmokeRequestHandler)


def main():
    parser = argparse.ArgumentParser(description='Model C TCP smoke detection server')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=51002)
    parser.add_argument('--timeout', type=float, default=45)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'config/smoke_detection.json'))
    parser.add_argument('--mock', action='store_true', help='Protocol testing only; no AI inference')
    args = parser.parse_args()
    detector = None
    if not args.mock:
        if __package__:
            from .smoke_detector import DetectionSettings, SmokeDetector
        else:
            from smoke_detector import DetectionSettings, SmokeDetector
        detector = SmokeDetector(DetectionSettings.from_file(args.config))
    with SmokeServer((args.host, args.port), args.timeout, detector) as server:
        mode = f'Model C / {detector.device}' if detector else 'MOCK ONLY (no AI)'
        print(f'{mode}: {server.server_address}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
