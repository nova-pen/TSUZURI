# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Exercise the generated setup cell without installing or loading models."""
import importlib.util
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class CaptionerSetupLogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'src/tagger'))
        try:
            spec = importlib.util.spec_from_file_location('setup_log_builder', ROOT / 'src/tagger/build_notebook.py')
            cls.builder = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.builder)
        finally:
            sys.path.pop(0)

    def run_setup(self, *, implementation='loaded = True', log='', returncode=0, error=None):
        with patch.object(self.builder, 'build', return_value=implementation):
            notebook = self.builder.build_notebook()
        source = ''.join(next(cell['source'] for cell in notebook['cells']
                              if cell['id'] == 'install-dependencies'))
        namespace = {'_ANIMA_TAGGER_BUILD': 'previous-build'}
        output, panels, output_at_display = StringIO(), [], []

        def install(command, **kwargs):
            kwargs['stdout'].write(log.encode('utf-8'))
            if error is not None:
                raise error
            return SimpleNamespace(returncode=returncode)

        def display(panel):
            panels.append(panel.data)
            output_at_display.append(output.getvalue())

        with patch('subprocess.run', side_effect=install), \
                patch('IPython.display.display', side_effect=display), redirect_stdout(output):
            exec(compile(source, '<captioner setup>', 'exec'), namespace)
        return namespace, output.getvalue(), panels, output_at_display

    def test_clean_success_has_no_log_panel(self):
        namespace, output, panels, _ = self.run_setup()
        self.assertTrue(namespace['_setup_ready'])
        self.assertIn('_ANIMA_TAGGER_BUILD', namespace)
        self.assertIn('準備ができました', output)
        self.assertEqual(panels, [])

    def test_nonfatal_pip_diagnostic_remains_available_below_success(self):
        namespace, _, panels, at_display = self.run_setup(log='ERROR: dependency conflict\n')
        self.assertTrue(namespace['_setup_ready'])
        self.assertIn('_ANIMA_TAGGER_BUILD', namespace)
        self.assertEqual(len(panels), 1)
        self.assertIn('<details>', panels[0])
        self.assertNotIn('<details open>', panels[0])
        self.assertIn('ERROR: dependency conflict', panels[0])
        self.assertIn('準備ができました', at_display[0])
        self.assertTrue(at_display[0].endswith('\n\n'))

    def test_failed_install_expands_escaped_redacted_log_after_failure(self):
        private = '/content/drive/MyDrive/private_example/file.txt'
        token = 'hf_' + 'x' * 32
        namespace, output, panels, at_display = self.run_setup(
            log=f'ERROR: install failed\n{private}\n{token}\n<script>alert(1)</script>\n', returncode=1)
        self.assertFalse(namespace['_setup_ready'])
        self.assertNotIn('_ANIMA_TAGGER_BUILD', namespace)
        self.assertNotIn('loaded', namespace)
        self.assertEqual(len(panels), 1)
        self.assertIn('<details open>', panels[0])
        self.assertIn('終了コード 1', panels[0])
        self.assertIn('&lt;script&gt;', panels[0])
        self.assertNotIn('<script>', panels[0])
        self.assertNotIn(private, output + panels[0])
        self.assertNotIn(token, output + panels[0])
        self.assertIn('準備できませんでした', at_display[0])
        self.assertTrue(at_display[0].endswith('\n\n'))

    def test_import_failure_or_interrupt_never_marks_setup_ready(self):
        for implementation, diagnostic in (
                ('raise ImportError("backend unavailable")', 'ImportError: backend unavailable'),
                ('raise KeyboardInterrupt()', '準備を停止しました')):
            with self.subTest(implementation=implementation):
                namespace, output, panels, _ = self.run_setup(implementation=implementation)
                self.assertFalse(namespace['_setup_ready'])
                self.assertNotIn('_ANIMA_TAGGER_BUILD', namespace)
                self.assertNotIn('準備ができました', output)
                self.assertEqual(len(panels), 1)
                self.assertIn('<details open>', panels[0])
                self.assertIn(diagnostic, panels[0])

    def test_timeout_and_log_creation_failure_show_diagnostics(self):
        error = subprocess.TimeoutExpired(['python', '-m', 'pip'], 1200)
        namespace, _, panels, _ = self.run_setup(error=error)
        self.assertFalse(namespace['_setup_ready'])
        self.assertIn('タイムアウト', panels[0])
        with patch('tempfile.TemporaryFile', side_effect=OSError('setup log unavailable')):
            namespace, _, panels, _ = self.run_setup()
        self.assertFalse(namespace['_setup_ready'])
        self.assertNotIn('_ANIMA_TAGGER_BUILD', namespace)
        self.assertEqual(len(panels), 1)
        self.assertIn('<details open>', panels[0])
        self.assertIn('OSError: setup log unavailable', panels[0])


if __name__ == '__main__':
    unittest.main()
