# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Keep image decoding isolated and reject an incorrect worker version."""
import importlib.util
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
spec = importlib.util.spec_from_file_location('image_environment_trainer', ROOT / 'src/trainer/trainer.py')
trainer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trainer
spec.loader.exec_module(trainer)


class ImageEnvironmentTests(unittest.TestCase):
    def setUp(self):
        ready = patch.object(trainer, 'IMAGE_ENVIRONMENT_READY', None)
        ready.start()
        self.addCleanup(ready.stop)

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'src/tagger'))
        try:
            spec = importlib.util.spec_from_file_location('image_environment_builder', ROOT / 'src/tagger/build_notebook.py')
            builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(builder)
        finally:
            sys.path.pop(0)
        packages = [line.strip() for line in (ROOT / 'src/tagger/requirements.txt').read_text().splitlines()
                    if line.strip() and not line.startswith('#')]
        cls.captioner = {}
        exec(compile(builder.setup_helpers(packages), '<captioner setup>', 'exec'), cls.captioner)

    def test_trainer_reuses_prepared_worker_without_changing_kernel_packages(self):
        key = (sys.executable, '13.0.0')
        with patch.object(trainer, 'training_python', return_value=Path(sys.executable)), \
                patch.object(trainer, 'IMAGE_ENVIRONMENT_READY', key), \
                patch.object(trainer.CommandRunner, 'run') as install:
            trainer.prepare_image_environment()
            install.assert_not_called()

    def test_trainer_targets_owned_environment_with_old_kernel_decoder_loaded(self):
        old_decoder = SimpleNamespace(__version__='12.3.0')
        owned_python = Path('/owned/image/bin/python')
        with patch.dict(sys.modules, {'PIL': old_decoder}), \
                patch.object(trainer, 'training_python', return_value=owned_python), \
                patch.object(trainer, 'prepare_training_venv') as prepare, \
                patch.object(trainer.CommandRunner, 'run', side_effect=['', '13.0.0\n']) as run, \
                redirect_stdout(StringIO()):
            trainer.prepare_image_environment()
            prepare.assert_called_once()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertTrue(all(command[0] == str(owned_python) for command in commands))
            self.assertIn('Pillow==13.0.0', commands[0])
            self.assertIn('-I', commands[1])
            self.assertIs(sys.modules['PIL'], old_decoder)
            self.assertEqual(old_decoder.__version__, '12.3.0')
            self.assertEqual(trainer.IMAGE_ENVIRONMENT_READY, (str(owned_python), '13.0.0'))

    def test_trainer_rejects_wrong_worker_version_after_successful_pip(self):
        with patch.object(trainer, 'prepare_training_venv'), \
                patch.object(trainer.CommandRunner, 'run', side_effect=['', '12.3.0\n']), \
                redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, '固定版と一致しません'):
                trainer.prepare_image_environment()
            self.assertIsNone(trainer.IMAGE_ENVIRONMENT_READY)

    def test_trainer_does_not_continue_after_failed_install(self):
        with patch.object(trainer, 'prepare_training_venv'), \
                patch.object(trainer.CommandRunner, 'run', side_effect=trainer.CommandFailed('Pillow', 1, 'ERROR: install failed')), \
                redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, '準備できません'):
                trainer.prepare_image_environment()
            self.assertIsNone(trainer.IMAGE_ENVIRONMENT_READY)

    def test_captioner_never_installs_pillow_in_kernel_or_requires_restart(self):
        for loaded in ('12.3.0', '13.0.0'):
            with self.subTest(loaded=loaded), \
                    patch.dict(sys.modules, {'PIL': SimpleNamespace(__version__=loaded)}), \
                    patch.object(self.captioner['subprocess'], 'run', return_value=SimpleNamespace(returncode=0)) as install, \
                    redirect_stdout(StringIO()):
                ready, log = self.captioner['_prepare_tagger_environment']()
                self.assertTrue(ready, log)
                commands = [call.args[0] for call in install.call_args_list]
                pillow = [command for command in commands if 'Pillow==13.0.0' in command]
                self.assertEqual(len(pillow), 1)
                self.assertIn('--python', pillow[0])
                self.assertEqual(pillow[0][pillow[0].index('--python') + 1], str(self.captioner['captioner_image_python']()))
                self.assertNotIn('Pillow==13.0.0', commands[-1])
                self.assertEqual(sys.modules['PIL'].__version__, loaded)
                self.assertNotIn('再起動', log)

    def test_captioner_stops_after_failed_image_environment_setup(self):
        with patch.object(self.captioner['subprocess'], 'run', return_value=SimpleNamespace(returncode=1)) as install, \
                redirect_stdout(StringIO()):
            ready, log = self.captioner['_prepare_tagger_environment']()
        self.assertFalse(ready)
        self.assertIn('終了コード 1', log)
        install.assert_called_once()

    def test_unsupported_python_does_not_attempt_install(self):
        with patch.object(sys, 'version_info', (3, 10)), \
                patch.object(trainer.CommandRunner, 'run') as install, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, '3.11'):
                trainer.prepare_image_environment()
            ready, log = self.captioner['_prepare_tagger_environment']()
            self.assertFalse(ready)
            self.assertIn('3.11', log)
            install.assert_not_called()


if __name__ == '__main__':
    unittest.main()
