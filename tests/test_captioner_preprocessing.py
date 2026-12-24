# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Preserve the original image transforms across the process boundary."""
import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'src/tagger'))
import image_worker
from model import WDEVA02Large


def original_preprocess(path, size=448):
    with Image.open(path, formats=('PNG', 'JPEG', 'WEBP')) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert('RGBA')
        background = Image.new('RGBA', image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image).convert('RGB')
        side = max(image.size)
        canvas = Image.new('RGB', (side, side), 'white')
        canvas.paste(image, ((side-image.width)//2, (side-image.height)//2))
        canvas = canvas.resize((size, size), Image.Resampling.BICUBIC)
        return np.ascontiguousarray(np.asarray(canvas, dtype=np.float32)[None, :, :, ::-1])


class CaptionerPreprocessingTests(unittest.TestCase):
    def setUp(self):
        worker = patch.object(image_worker, 'captioner_image_python', return_value=Path(sys.executable))
        worker.start()
        self.addCleanup(worker.stop)

    def test_wd_square_padding_is_bounded_without_large_allocations(self):
        for dimensions, resized in (((4095, 1), None), ((4096, 1), None),
                                    ((4097, 1), (4096, 1)), ((8192, 4096), (4096, 2048)),
                                    ((1, 100000), (1, 4096)), ((100000, 1), (4096, 1))):
            with self.subTest(dimensions=dimensions):
                allocations, resizes, written = [], [], []

                class MockImage:
                    def __init__(self, size, mode='RGBA'):
                        self.size, self.mode = size, mode
                        self.width, self.height = size

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        pass

                    def load(self):
                        pass

                    def convert(self, mode):
                        return MockImage(self.size, mode)

                    def resize(self, size, resample):
                        resizes.append((self.size, size))
                        return MockImage(size, self.mode)

                    def paste(self, image, offset):
                        pass

                    def tobytes(self):
                        return b'mocked processed pixels'

                def new_image(mode, size, color):
                    # Fail before allocating the square if the guard regresses.
                    if mode == 'RGB' and max(size) > 4096:
                        raise AssertionError('Unbounded square allocation')
                    if mode == 'RGB':
                        allocations.append(size)
                    return MockImage(size, mode)

                def composite(background, image):
                    return image

                pillow = SimpleNamespace(__version__=image_worker.CAPTIONER_PILLOW_VERSION,
                    Image=SimpleNamespace(open=lambda *args, **kwargs: MockImage(dimensions),
                        new=new_image, alpha_composite=composite, Resampling=Image.Resampling),
                    ImageOps=SimpleNamespace(exif_transpose=lambda image: image))
                request = json.dumps(dict(paths=['sample.png'], action='wd', size=448))
                with patch.dict(sys.modules, {'PIL': pillow}), \
                        patch.object(sys, 'argv', ['worker', 'request.json', 'result.json', pillow.__version__]), \
                        patch.object(Path, 'read_text', return_value=request), \
                        patch.object(Path, 'write_text', side_effect=lambda value, **kwargs: written.append(json.loads(value))), \
                        patch.object(Path, 'write_bytes', return_value=0):
                    exec(compile(image_worker.CAPTIONER_IMAGE_SCRIPT, '<mocked image worker>', 'exec'), {})
                self.assertEqual(written, [[dict(width=448, height=448, data='', error='')]])
                side = min(4096, max(dimensions))
                self.assertEqual(allocations, [(side, side)])
                if resized is not None:
                    self.assertIn((dimensions, resized), resizes)
                else:
                    self.assertEqual(resizes, [((side, side), (448, 448))])

    def test_inference_tensors_match_original_for_modes_exif_and_alpha(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            rgb = Image.fromarray(np.arange(31*47*3, dtype=np.uint8).reshape(31, 47, 3))
            images = [(rgb, 'PNG'), (rgb.convert('RGBA'), 'PNG'), (rgb.convert('L'), 'PNG'),
                      (rgb.convert('P'), 'PNG'), (rgb.convert('L').convert('I;16'), 'PNG'),
                      (rgb.convert('CMYK'), 'JPEG'), (rgb, 'WEBP'), (rgb, 'JPEG')]
            images[1][0].putalpha(128)
            for index, (image, fmt) in enumerate(images):
                path = Path(folder) / f'example {index}.png'
                options = {}
                if index == 7:
                    exif = Image.Exif()
                    exif[274] = 6
                    options['exif'] = exif
                image.save(path, format=fmt, **options)
                paths.append(path)
            before = [path.read_bytes() for path in paths]
            expected = [original_preprocess(path) for path in paths]
            model = WDEVA02Large()
            model.input_name, model.output_name = 'input', 'output'
            model.id_to_tag = {0: '1girl'}
            model.categories = np.asarray([0])
            model.batch_size, model.fixed_batch = 3, 3
            captured = []
            def infer(names, feed):
                tensor = feed['input']
                captured.append(tensor)
                return [np.ones((len(tensor), 1), dtype=np.float32)]
            model.session = SimpleNamespace(run=infer)
            with patch.object(model, 'load'), \
                    patch.dict(sys.modules, {'PIL': SimpleNamespace(__version__='12.3.0')}), \
                    patch.object(Image, 'open', side_effect=AssertionError('kernel decoder used')):
                tags = model.predict_batch(paths)
            self.assertEqual(len(tags), len(paths))
            self.assertTrue(all([tag.name for tag in row] == ['1girl'] for row in tags))
            for offset, tensor in zip(range(0, len(paths), 3), captured):
                chunk = expected[offset:offset+3]
                chunk += [chunk[-1]] * (3-len(chunk))
                np.testing.assert_array_equal(tensor, np.concatenate(chunk))
            self.assertEqual(before, [path.read_bytes() for path in paths])

    def test_generated_setup_keeps_worker_usable_after_embedding(self):
        spec = importlib.util.spec_from_file_location('captioner_worker_builder', ROOT / 'src/tagger/build_notebook.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        notebook = builder.build_notebook()
        setup = next(''.join(cell['source']) for cell in notebook['cells'] if cell['id'] == 'install-dependencies')
        namespace = {}
        with patch('subprocess.run', return_value=SimpleNamespace(returncode=0)), \
                patch('IPython.display.display'), redirect_stdout(StringIO()):
            exec(compile(setup, '<generated setup>', 'exec'), namespace)
        self.assertIn('_ANIMA_TAGGER_BUILD', namespace)
        with tempfile.TemporaryDirectory() as folder:
            app = namespace['AnimaTaggerApp'](folder, tagger=SimpleNamespace())
            app.create_project('sample')
            Image.new('RGB', (32, 24)).save(app.dataset_dir / 'sample.png')
            with patch.dict(namespace, captioner_image_python=lambda: Path(sys.executable)), \
                    patch.dict(sys.modules, {'PIL': SimpleNamespace(__version__='12.3.0')}), \
                    patch.object(Image, 'open', side_effect=AssertionError('kernel decoder used')):
                self.assertEqual(app.scan_images()['count'], 1)
                self.assertTrue(app._thumbnail('sample.png').startswith('data:image/jpeg;base64,'))


if __name__ == '__main__':
    unittest.main()
