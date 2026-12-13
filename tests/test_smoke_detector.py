# Model C ulanishi, chizish qoidalari va CPU fallbackni tekshiradi; sun'iy testlar ground truth emas.
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from servers.smoke_detector import DetectionSettings, ROOT, SMOKE_BLUE_BGR, LABEL_MARGIN, SmokeDetector, TRUSTED_MODELS
from servers.smoke_server import SmokeServer, process_request
from tests.test_smoke_server import PNG, request


class SettingsTests(unittest.TestCase):
    def test_invalid_settings(self):
        for changes in (dict(imgsz=800), dict(confidence=float('nan')), dict(iou=1),
                        dict(device='tpu'), dict(annotation_directory='samples'), dict(save_annotations='yes')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                DetectionSettings(**changes)

    def test_real_response_keeps_protocol(self):
        detector = Mock(model_name='industrial_fire_smoke.pt')
        detector.detect.return_value = dict(width=1, height=1, detections=[dict(class_name='smoke')])
        value = request()
        result = process_request(value, detector)
        self.assertTrue(result['ok'] and result['smoke'])
        self.assertFalse(result['fire'])
        self.assertEqual(result['result'], 'smoke_detected')
        for key in ('uid', 'fname', 'camera_index', 'lane_index'):
            self.assertEqual(result[key], value[key])
        detector.detect.assert_called_once_with(PNG)

    def test_inference_failure_is_not_a_mock_success(self):
        detector = Mock(model_name='industrial_fire_smoke.pt')
        detector.detect.side_effect = RuntimeError('failed')
        with self.assertLogs(level='ERROR'):
            result = process_request(request(), detector)
        self.assertFalse(result['ok'])
        self.assertEqual(result['result'], 'inference_error')
        self.assertEqual(result['model'], 'industrial_fire_smoke.pt')

    def test_untrusted_checkpoint_is_rejected_before_import(self):
        detector = object.__new__(SmokeDetector)
        detector.weights = ROOT / 'config/smoke_detection.json'
        with self.assertRaisesRegex(ValueError, 'trusted Model C'):
            detector._verify_checkpoint()

    # V1 xeshi V3 yo'lida qabul qilinmaydi; model yuklagichi chaqirilmasligi kerak.
    def test_hash_must_match_selected_version_before_loading(self):
        detector = object.__new__(SmokeDetector)
        detector.weights = ROOT / 'models/v3/best.pt'
        detector.yolo = Mock()
        for sha in ('0' * 64, TRUSTED_MODELS['models/v1/best.pt'][0]):
            with self.subTest(sha=sha), patch.object(Path, 'open'), patch(
                    'servers.smoke_detector.hashlib.file_digest', return_value=Mock(hexdigest=lambda: sha)):
                with self.assertRaisesRegex(ValueError, 'trusted Model C'):
                    detector._load_model()
        detector.yolo.assert_not_called()

    def test_boxes_are_finite_clamped_and_smoke_only(self):
        detector = object.__new__(SmokeDetector)
        detector.lock = threading.Lock()
        detector.settings = DetectionSettings()
        detector.device = 'cpu'
        detector.fallback_reason = None
        detector.synchronize = Mock()
        result = Mock()
        result.boxes.data.detach.return_value.cpu.return_value.tolist.return_value = [
            [-5, -3, 200, 120, .7, 0], [10, 10, 30, 30, .9, 1],
            [10, 10, 30, 30, .14, 0], [30, 10, 10, 30, .8, 0],
            [float('nan'), 10, 30, 30, .8, 0],
        ]
        detector._predict = Mock(return_value=result)
        response = detector.predict(Mock(shape=(100, 150, 3)))
        self.assertEqual(response['detections'], [dict(
            class_id=0, class_name='smoke', confidence=.7, xyxy=[0., 0., 150., 100.])])

    def test_device_selection(self):
        cases = [
            ('auto', True, True, 'cuda:0'), ('auto', False, True, 'mps'),
            ('auto', False, False, 'cpu'), ('auto', False, None, 'cpu'),
            ('cpu', True, True, 'cpu'), ('cuda', True, False, 'cuda:0'),
            ('cuda', False, True, 'cpu'), ('mps', True, True, 'mps'),
            ('mps', True, False, 'cpu'),
        ]
        for requested, cuda, mps, expected in cases:
            with self.subTest(requested=requested, cuda=cuda, mps=mps):
                detector = object.__new__(SmokeDetector)
                detector.settings = DetectionSettings(device=requested)
                backends = SimpleNamespace()
                if mps is not None:
                    backends.mps = SimpleNamespace(is_available=lambda: mps)
                detector.torch = SimpleNamespace(
                    cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends)
                device, reason = detector._select_device()
                self.assertEqual(device, expected)
                self.assertEqual(reason is not None, expected == 'cpu' and requested != 'cpu')

    def test_cuda_synchronization(self):
        detector = object.__new__(SmokeDetector)
        detector.device = 'cuda:0'
        detector.torch = Mock()
        detector.synchronize()
        detector.torch.cuda.synchronize.assert_called_once_with('cuda:0')
        detector.torch.mps.synchronize.assert_not_called()

    def test_accelerator_runtime_failure_retries_on_cpu(self):
        for device in ('mps', 'cuda:0'):
            with self.subTest(device=device):
                self.check_cpu_retry(device)

    def check_cpu_retry(self, device):
        detector = object.__new__(SmokeDetector)
        detector.lock = threading.Lock()
        detector.device = device
        detector.settings = DetectionSettings()
        detector.synchronize = Mock()
        detector._load_model = Mock(return_value='cpu-model')
        result = Mock()
        result.boxes.data.detach.return_value.cpu.return_value.tolist.return_value = []
        detector._predict = Mock(side_effect=[RuntimeError('MPS failure'), result])
        image = Mock(shape=(10, 20, 3))
        with self.assertLogs(level='WARNING'):
            response = detector.predict(image)
        self.assertEqual(response['device'], 'cpu')
        self.assertTrue(response['cpu_fallback'])
        self.assertEqual(detector._predict.call_count, 2)


@unittest.skipUnless(os.environ.get('RUN_MODEL_TESTS') == '1', 'Set RUN_MODEL_TESTS=1 with inference dependencies')
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / 'output').mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=ROOT / 'output', prefix='test-')
        cls.addClassCleanup(directory.cleanup)
        cls.detector = SmokeDetector(DetectionSettings(
            annotation_directory=str(Path(directory.name).relative_to(ROOT))))

    # Faol sozlama eksperimental V3 vaznini smoke sinfi bilan yuklaydi.
    def test_active_configuration_loads_trusted_v3(self):
        settings = DetectionSettings.from_file(ROOT / 'config/smoke_detection.json')
        self.assertEqual(settings.weights, 'models/v3/best.pt')
        self.assertEqual((settings.imgsz, settings.confidence, settings.iou), (960, .15, .45))
        detector = SmokeDetector(replace(settings, save_annotations=False))
        result = detector.detect(PNG)
        self.assertEqual((result['width'], result['height']), (1, 1))
        self.assertEqual(detector.model_name, 'best.pt')
        self.assertEqual(detector.model.names, {0: 'smoke'})

    def test_v1_v2_rollback_checkpoints_load(self):
        for version in ('v1', 'v2'):
            with self.subTest(version=version):
                detector = SmokeDetector(DetectionSettings(
                    weights=f'models/{version}/best.pt', save_annotations=False))
                self.assertEqual(detector.model.names, {0: 'smoke'})
                self.assertEqual(detector.detect(PNG)['detections'], [])

    def test_annotations_use_blue_and_preserve_pixels_without_detections(self):
        detector = self.detector
        image = detector.np.full((100, 150, 3), 255, dtype=detector.np.uint8)
        original = image.copy()
        path, padding = detector.save_annotation(image, [])
        saved = detector.cv2.imread(str(ROOT / path))
        self.assertEqual(padding, 0)
        self.assertTrue(detector.np.array_equal(saved, original))
        path, padding = detector.save_annotation(image, [dict(class_name='smoke', confidence=.75, xyxy=[20, 40, 100, 80])])
        saved = detector.cv2.imread(str(ROOT / path))
        self.assertEqual(tuple(saved[40 + padding, 20]), SMOKE_BLUE_BGR)
        self.assertEqual(tuple(saved[40 + padding, 18]), SMOKE_BLUE_BGR)
        self.assertTrue(detector.np.array_equal(image, original))

    def test_subthreshold_boxes_are_not_drawn(self):
        detector = self.detector
        image = detector.np.zeros((100, 150, 3), dtype=detector.np.uint8)
        path, padding = detector.save_annotation(image, [dict(class_name='smoke', confidence=.14, xyxy=[20, 40, 100, 80])])
        self.assertEqual(padding, 0)
        self.assertTrue(detector.np.array_equal(detector.cv2.imread(str(ROOT / path)), image))

    def test_top_label_has_space_and_fire_is_not_drawn(self):
        detector = self.detector
        image = detector.np.zeros((100, 150, 3), dtype=detector.np.uint8)
        smoke = dict(class_name='smoke', confidence=.9, xyxy=[20, 0, 100, 80])
        path, padding = detector.save_annotation(image, [smoke])
        self.assertEqual(padding, LABEL_MARGIN)
        saved = detector.cv2.imread(str(ROOT / path))
        self.assertEqual(tuple(saved[LABEL_MARGIN, 20]), SMOKE_BLUE_BGR)
        path, padding = detector.save_annotation(image, [dict(class_name='fire', confidence=.8, xyxy=[20, 40, 100, 80])])
        self.assertTrue(detector.np.array_equal(detector.cv2.imread(str(ROOT / path)), image))

    def test_decoding_failure_is_rejected(self):
        with self.assertRaises(ValueError):
            self.detector.detect(b'not an image')

    def test_unavailable_accelerators_run_real_cpu_inference(self):
        with patch.object(self.detector.torch.cuda, 'is_available', return_value=False), patch.object(
                self.detector.torch.backends, 'mps', SimpleNamespace(is_available=lambda: False), create=True):
            detector = SmokeDetector(DetectionSettings(save_annotations=False))
        response = detector.detect(PNG)
        self.assertEqual(response['device'], 'cpu')
        self.assertTrue(response['cpu_fallback'])
        self.assertEqual((response['width'], response['height']), (1, 1))

    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
    def test_node_client_against_real_model(self):
        self.check_node_client(self.detector)

    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable')
    def test_node_client_against_cpu_model(self):
        detector = SmokeDetector(replace(self.detector.settings, device='cpu'))
        self.check_node_client(detector)

    # Asl client ikkala qurilmada ham bir xil TCP shartnomasini saqlashi kerak.
    def check_node_client(self, detector):
        positive = ROOT / 'samples/smoke.jpg'
        negative = ROOT / 'samples/101.jpg'
        if not positive.exists() or not negative.exists():
            self.skipTest('Local integration images unavailable')
        server = SmokeServer(('127.0.0.1', 0), detector=detector)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            result = subprocess.run(['node', str(ROOT / 'client/odette_fire_server.js'),
                                     str(server.server_address[1]), '127.0.0.1', str(positive), str(negative)],
                                    capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)
            decoder = json.JSONDecoder()
            output = result.stdout.lstrip()
            responses = []
            while output:
                value, end = decoder.raw_decode(output)
                responses.append(value)
                output = output[end:].lstrip()
            self.assertEqual(len(responses), 2)
            self.assertNotEqual(responses[0]['uid'], responses[1]['uid'])
            self.assertTrue(responses[0]['smoke'], 'V3 should detect smoke in the regression sample')
            for response in responses:
                self.assertTrue(response['ok'])
                self.assertFalse(response['fire'])
                self.assertEqual(response['model'], 'best.pt')
                self.assertTrue(all(box['class_name'] == 'smoke' for box in response['detections']))
                self.assertEqual(response['smoke'], bool(response['detections']))
                self.assertEqual(response['result'], 'smoke_detected' if response['smoke'] else 'no_smoke_detected')
                for box in response['detections']:
                    self.assertEqual(box['class_id'], 0)
                    self.assertGreaterEqual(box['confidence'], .15)
                    x1, y1, x2, y2 = box['xyxy']
                    self.assertTrue(0 <= x1 < x2 <= response['width'])
                    self.assertTrue(0 <= y1 < y2 <= response['height'])
                self.assertTrue((ROOT / response['annotated_image']).exists())
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == '__main__':
    unittest.main()
