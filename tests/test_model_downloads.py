# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Offline checks for official model storage and pinned-content verification."""
import hashlib
import importlib.util
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'trainer' / 'trainer.py'
spec = importlib.util.spec_from_file_location('model_download_trainer', SOURCE)
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)


class FakeDownload:
    def __init__(self, content):
        self.content = content
        self.calls = 0
        self.destinations = []

    def run(self, command, label, **kwargs):
        self.calls += 1
        self.destinations.append(Path(command[-1]))
        target = Path(command[-1]) / command[-2]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.content)


class ModelDownloadTests(unittest.TestCase):
    def test_folder_metadata_must_be_local_and_size_limited(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            shard = directory / 'shard.safetensors'
            shard.write_bytes(b'dummy shard')
            metadata = {
                'config.json': ('{"model_type":"qwen3","hidden_size":1024}', 1),
                'tokenizer.json': ('{}', 64),
                'model.safetensors.index.json': ('{"weight_map":{"weight":"shard.safetensors"}}', 8),
            }
            for name, (contents, _) in metadata.items():
                (directory / name).write_text(contents, encoding='utf-8')
            self.assertEqual(trainer.qwen_model_files(directory), [shard])
            resolve = Path.resolve
            for name, (contents, limit_mib) in metadata.items():
                path = directory / name
                with self.subTest(name=name):
                    outside = root / name
                    outside.write_text(contents, encoding='utf-8')
                    with patch.object(Path, 'resolve', lambda p: outside if p == path else resolve(p)):
                        with self.assertRaises(ValueError):
                            trainer.model_selection('qwen3', str(directory), root)
                    with path.open('ab') as handle:
                        handle.truncate(limit_mib * 1024 * 1024 + 1)
                    with self.assertRaises(ValueError):
                        trainer.model_selection('qwen3', str(directory), root)
                    path.write_text(contents, encoding='utf-8')

    def test_temporary_models_stay_local_reuse_cache_and_download_on_a_fresh_runtime(self):
        content = b'dummy temporary official model'
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(trainer, 'prepare_model_download_environment') as prepare, \
                patch.dict(trainer.OFFICIAL_MODEL_SHA256, {kind: expected for kind in trainer.ASSET_FILES}):
            drive = Path(folder) / 'drive'
            drive.mkdir()
            for name in ('first-runtime', 'fresh-runtime'):
                runtime = Path(folder) / name
                with patch.object(trainer, 'TEMP_MODEL_ROOT', runtime), patch.object(tempfile, 'tempdir', str(drive)):
                    for kind in trainer.ASSET_FILES:
                        runner = FakeDownload(content)
                        result = trainer.download_temporary_model(kind, runner)
                        path = Path(result['path'])
                        self.assertTrue(path.is_relative_to(runtime))
                        self.assertEqual(path.read_bytes(), content)
                        selection = trainer.model_selection(kind, str(path), drive)
                        self.assertEqual(selection['path'], path)
                        self.assertFalse(selection['download'])
                        self.assertEqual(trainer.download_temporary_model(kind, runner)['path'], str(path))
                        self.assertEqual(runner.calls, 1)
                        self.assertTrue(all(destination.is_relative_to(runtime) for destination in runner.destinations))
            self.assertEqual(prepare.call_count, 6)
            self.assertEqual(list(drive.iterdir()), [])

    def test_temporary_download_rejects_redirected_or_mounted_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'runtime'
            for target, method, value in ((Path, 'is_symlink', True), (trainer.os.path, 'ismount', True),
                                          (Path, 'resolve', Path(folder) / 'drive')):
                with self.subTest(method=method), patch.object(trainer, 'TEMP_MODEL_ROOT', root), \
                        patch.object(target, method, return_value=value), \
                        patch.object(trainer, 'download_official_model') as download:
                    with self.assertRaises(ValueError):
                        trainer.download_temporary_model('dit', FakeDownload(b'unused'))
                    download.assert_not_called()

    def test_temporary_download_worker_keeps_hub_and_xet_caches_local(self):
        content = b'dummy official model'
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'runtime'
            environment = {key: str(Path(folder) / 'drive-cache')
                           for key in ('HF_HOME', 'HF_HUB_CACHE', 'HF_XET_CACHE')}

            def run(command, label, **kwargs):
                scratch = Path(command[-1])
                def download(**options):
                    for key in ('HF_HOME', 'HF_HUB_CACHE', 'HF_XET_CACHE'):
                        self.assertTrue(Path(environment[key]).is_relative_to(scratch))
                    self.assertFalse(options['token'])
                    path = Path(options['local_dir']) / options['filename']
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                modules = {'os': SimpleNamespace(path=trainer.os.path, environ=environment),
                           'huggingface_hub': SimpleNamespace(hf_hub_download=download)}
                with patch.dict(sys.modules, modules), \
                        patch.object(sys, 'argv', ['-c', command[-2], command[-1]]):
                    exec(compile(command[2], '<mocked model download>', 'exec'), {})

            with patch.object(trainer, 'TEMP_MODEL_ROOT', root), \
                    patch.object(trainer, 'prepare_model_download_environment'), \
                    patch.dict(trainer.OFFICIAL_MODEL_SHA256, {'dit': expected}):
                result = trainer.download_temporary_model('dit', SimpleNamespace(run=run))
            self.assertEqual(Path(result['path']).read_bytes(), content)
            self.assertFalse((Path(folder) / 'drive-cache').exists())

    def test_download_returns_verified_paths_and_reuses_cached_models(self):
        content = b'dummy official model'
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(trainer, 'prepare_model_download_environment') as prepare, \
                patch.dict(trainer.OFFICIAL_MODEL_SHA256, {kind: expected for kind in trainer.ASSET_FILES}):
            for kind in trainer.ASSET_FILES:
                runner = FakeDownload(content)
                first = trainer.download_official_model(kind, folder, runner)
                self.assertEqual(Path(first['path']).read_bytes(), content)
                self.assertEqual(trainer.download_official_model(kind, folder, runner)['path'], first['path'])
                self.assertEqual(runner.calls, 1)
            self.assertEqual(prepare.call_count, 3)

    def test_downloads_only_weights_and_reuses_verified_files_for_all_models(self):
        content = b'dummy model content'
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            for kind in trainer.ASSET_FILES:
                with self.subTest(kind=kind), patch.dict(trainer.OFFICIAL_MODEL_SHA256, {kind: expected}):
                    selection = trainer.model_selection(kind, '', folder)
                    runner = FakeDownload(content)
                    result = trainer.fetch_model(kind, selection, runner)
                    self.assertEqual(result.read_bytes(), content)
                    self.assertEqual(list(result.parent.iterdir()), [result])
                    self.assertEqual(trainer.fetch_model(kind, selection, runner), result)
                    self.assertEqual(runner.calls, 1)

    def test_existing_weights_do_not_require_old_json(self):
        content = b'dummy existing model'
        expected = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder, patch.dict(trainer.OFFICIAL_MODEL_SHA256, {'dit': expected}):
            selection = trainer.model_selection('dit', '', folder)
            path = selection['path']
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
            runner = FakeDownload(b'not used')
            self.assertEqual(trainer.fetch_model('dit', selection, runner), path)
            old_record = path.with_name('.' + path.name + '.origin.json')
            old_record.write_text('obsolete record', encoding='utf-8')
            self.assertEqual(trainer.fetch_model('dit', selection, runner), path)
            self.assertEqual(old_record.read_text(encoding='utf-8'), 'obsolete record')
            self.assertEqual(runner.calls, 0)

    def test_mismatched_existing_file_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            selection = trainer.model_selection('dit', '', folder)
            path = selection['path']
            path.parent.mkdir(parents=True)
            path.write_bytes(b'unrelated existing file')
            runner = FakeDownload(b'not used')
            with self.assertRaises(ValueError):
                trainer.fetch_model('dit', selection, runner)
            self.assertEqual(path.read_bytes(), b'unrelated existing file')
            self.assertEqual(runner.calls, 0)

    def test_interrupted_model_copy_keeps_final_name_available_for_retry(self):
        content = b'complete model'
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                trainer.OFFICIAL_MODEL_SHA256, {'dit': hashlib.sha256(content).hexdigest()}):
            selection = trainer.model_selection('dit', '', folder)
            path = selection['path']
            def interrupt(source, target, size):
                target.write(source.read(1))
                self.assertFalse(path.exists())
                raise InterruptedError()
            with patch.object(trainer.shutil, 'copyfileobj', side_effect=interrupt), self.assertRaises(InterruptedError):
                trainer.fetch_model('dit', selection, FakeDownload(content))
            self.assertEqual(list(path.parent.iterdir()), [])
            self.assertEqual(trainer.fetch_model('dit', selection, FakeDownload(content)).read_bytes(), content)

    def test_model_created_during_copy_is_preserved(self):
        content = b'complete model'
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                trainer.OFFICIAL_MODEL_SHA256, {'dit': hashlib.sha256(content).hexdigest()}):
            selection = trainer.model_selection('dit', '', folder)
            path = selection['path']
            def concurrent_copy(source, target, size):
                target.write(source.read())
                path.write_bytes(b'other model')
            with patch.object(trainer.shutil, 'copyfileobj', side_effect=concurrent_copy), self.assertRaises(FileExistsError):
                trainer.fetch_model('dit', selection, FakeDownload(content))
            self.assertEqual(path.read_bytes(), b'other model')

    def test_bad_download_is_not_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            selection = trainer.model_selection('vae', '', folder)
            with self.assertRaises(ValueError):
                trainer.fetch_model('vae', selection, FakeDownload(b'corrupt download'))
            self.assertFalse(selection['path'].exists())
            self.assertEqual(list(Path(folder).rglob('*.json')), [])

    def test_te_folder_rejects_config_that_loads_remote_code(self):
        base = {'model_type': 'qwen3', 'hidden_size': 1024}
        cases = {
            'plain': (base, True),
            'built-in attention': ({**base, '_attn_implementation': 'sdpa', '_attn_implementation_autoset': True}, True),
            'hub attention': ({**base, '_attn_implementation_internal': 'example/kernel'}, False),
            'nested hub attention': ({**base, 'text_config': {'attn_implementation': 'example/kernel'}}, False),
            'auto_map': ({**base, 'auto_map': {'AutoModelForCausalLM': 'modeling.Model'}}, False),
        }
        for name, (config, accepted) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                (directory / 'config.json').write_text(trainer.json.dumps(config), encoding='utf-8')
                (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
                (directory / 'model.safetensors').write_bytes(b'dummy')
                if accepted:
                    self.assertEqual(trainer.qwen_model_files(directory), [directory / 'model.safetensors'])
                else:
                    with self.assertRaises(ValueError):
                        trainer.qwen_model_files(directory)


    def test_dependency_conflicts_do_not_mark_training_environment_ready(self):
        def run(command, label, **kwargs):
            if command[-2:] == ['pip', 'check']:
                raise trainer.CommandFailed(label, 1, 'ERROR: incompatible dependencies')
            return ''

        runner = SimpleNamespace(run=run, cancel=Event())
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(trainer, 'ENGINE_DIR', Path(folder)), \
                patch.object(trainer, 'ENVIRONMENT_READY', False), \
                patch.object(trainer, 'verify_engine'), \
                patch.object(trainer, 'prepare_training_venv'):
            with self.assertRaises(trainer.CommandFailed):
                trainer.ensure_environment(runner)
            self.assertFalse(trainer.ENVIRONMENT_READY)

    def test_te_folder_rejects_alternate_config_or_weights_with_valid_standard_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            model = directory / 'model.safetensors'
            model.write_bytes(b'dummy standard model')
            (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
            (root / 'outside.bin').write_bytes(b'dummy outside checkpoint')
            (directory / 'alternate.safetensors.index.json').write_text(trainer.json.dumps(
                {'metadata': {}, 'weight_map': {'weight': '../outside.bin'}}), encoding='utf-8')
            base = {'model_type': 'qwen3', 'hidden_size': 1024}
            alternate = 'alternate.safetensors.index.json'
            (directory / 'config.5.17.0.json').write_text(trainer.json.dumps(
                base | {'transformers_weights': alternate}), encoding='utf-8')
            config_path = directory / 'config.json'
            config_path.write_text(trainer.json.dumps(base), encoding='utf-8')
            self.assertEqual(trainer.qwen_model_files(directory), [model])
            cases = [{'transformers_weights': value} for value in (
                alternate, 'alternate.safetensors', 'adapter_model.bin', 'model.safetensors', None)]
            cases.extend((
                {'configuration_files': ['config.5.17.0.json']},
                {'attribute_map': {'transformers_weights': 'my_weight_filename'},
                 'my_weight_filename': alternate},
                {'__dict__': base | {'transformers_weights': alternate}},
            ))
            for overrides in cases:
                with self.subTest(overrides=overrides):
                    config_path.write_text(trainer.json.dumps(base | overrides), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'model.safetensors'):
                        trainer.qwen_model_files(directory)
                    with self.assertRaises(ValueError):
                        trainer.model_selection('qwen3', str(directory), root)

    def test_te_standard_single_precedes_index_without_falling_back_on_invalid_single(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            (directory / 'config.json').write_text(trainer.json.dumps(
                {'model_type': 'qwen3', 'hidden_size': 1024}), encoding='utf-8')
            (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
            model = directory / 'model.safetensors'
            model.write_bytes(b'dummy single model')
            shard = directory / 'shard.safetensors'
            shard.write_bytes(b'dummy shard')
            index = directory / 'model.safetensors.index.json'
            index.write_text('not valid JSON', encoding='utf-8')
            self.assertEqual(trainer.qwen_model_files(directory), [model])
            index.write_text(trainer.json.dumps(
                {'weight_map': {'weight': shard.name}}), encoding='utf-8')
            self.assertEqual(trainer.qwen_model_files(directory), [model])
            model.write_bytes(b'')
            with self.assertRaises(ValueError):
                trainer.qwen_model_files(directory)
            model.write_bytes(b'dummy single model')
            outside = root / 'outside.safetensors'
            outside.write_bytes(b'dummy outside model')
            original_resolve = Path.resolve
            def resolve(path, *args, **kwargs):
                return outside if path == model else original_resolve(path, *args, **kwargs)
            with patch.object(Path, 'resolve', resolve), self.assertRaises(ValueError):
                trainer.qwen_model_files(directory)

    def test_te_shard_index_checks_resolved_location_and_rejects_malformed_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            (directory / 'config.json').write_text(trainer.json.dumps(
                {'model_type': 'qwen3', 'hidden_size': 1024}), encoding='utf-8')
            (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
            (directory / 'shard.safetensors').write_bytes(b'dummy shard')
            index = directory / 'model.safetensors.index.json'
            for contents in ('not JSON', '{}', '{"weight_map": []}',
                             '{"weight_map": {"weight": 1}}', '{"weight_map": {}}'):
                with self.subTest(contents=contents):
                    index.write_text(contents, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        trainer.qwen_model_files(directory)
            valid = trainer.json.dumps({'weight_map': {'weight': 'shard.safetensors'}})
            index.write_text(valid, encoding='utf-8')
            outside_index = root / 'outside.index.json'
            outside_index.write_text(valid, encoding='utf-8')
            original_resolve = Path.resolve
            def resolve(path, *args, **kwargs):
                return outside_index if path == index else original_resolve(path, *args, **kwargs)
            with patch.object(Path, 'resolve', resolve), self.assertRaises(ValueError):
                trainer.qwen_model_files(directory)

    def test_te_single_model_checks_resolved_location(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            (directory / 'config.json').write_text(trainer.json.dumps(
                {'model_type': 'qwen3', 'hidden_size': 1024}), encoding='utf-8')
            (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
            model = directory / 'model.safetensors'
            model.write_bytes(b'dummy')
            inside = directory / 'inside.safetensors'
            inside.write_bytes(b'inside')
            outside = root / 'outside.safetensors'
            outside.write_bytes(b'outside')
            self.assertEqual(trainer.qwen_model_files(directory), [model])
            original_resolve = Path.resolve
            for target, accepted in ((inside, True), (outside, False)):
                with self.subTest(inside=accepted):
                    def resolve(path, *args, **kwargs):
                        return target if path == model else original_resolve(path, *args, **kwargs)
                    with patch.object(Path, 'resolve', resolve):
                        if accepted:
                            self.assertEqual(trainer.qwen_model_files(directory), [inside])
                        else:
                            with self.assertRaises(ValueError):
                                trainer.qwen_model_files(directory)

    def test_te_shards_cannot_reference_outside_or_nonregular_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / 'qwen'
            directory.mkdir()
            (directory / 'config.json').write_text(trainer.json.dumps(
                {'model_type': 'qwen3', 'hidden_size': 1024}), encoding='utf-8')
            (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
            (directory / 'valid.safetensors').write_bytes(b'dummy')
            (root / 'outside.safetensors').write_bytes(b'outside')
            (directory / 'folder.safetensors').mkdir()
            (directory / 'empty.safetensors').touch()
            (directory / 'unsafe.bin').write_bytes(b'dummy checkpoint')
            cases = {
                'valid.safetensors': True,
                '../outside.safetensors': False,
                str(root / 'outside.safetensors'): False,
                'missing.safetensors': False,
                'folder.safetensors': False,
                'empty.safetensors': False,
                'unsafe.bin': False,
            }
            for name, accepted in cases.items():
                with self.subTest(name=name):
                    (directory / 'model.safetensors.index.json').write_text(trainer.json.dumps(
                        {'weight_map': {'weight': name}}), encoding='utf-8')
                    if accepted:
                        self.assertEqual(trainer.qwen_model_files(directory),
                                         [directory / 'valid.safetensors'])
                    else:
                        with self.assertRaises(ValueError):
                            trainer.qwen_model_files(directory)


if __name__ == '__main__':
    unittest.main()
