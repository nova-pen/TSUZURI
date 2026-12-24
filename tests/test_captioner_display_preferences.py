# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Persist only explicitly applied display choices in the selected storage."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/tagger')]
from anima_tagger import AnimaTaggerApp
from ui_i18n import UI_LANGUAGES, ui_set_language


class CaptionerDisplayPreferencesTests(unittest.TestCase):
    def tearDown(self):
        ui_set_language('ja')

    def test_first_launch_is_read_only_and_applied_choices_survive_new_app(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            app = AnimaTaggerApp(root, tagger=SimpleNamespace())
            self.assertEqual(app.load_display_settings()['values'], dict(ui_language='ja', ui_theme='light'))
            self.assertEqual(list(root.iterdir()), [])
            path = root / '.anima_captioner/ui_settings.json'
            for language in UI_LANGUAGES:
                with self.subTest(language=language):
                    expected = dict(ui_language=language, ui_theme='dark')
                    app.apply_display_settings(expected)
                    content = path.read_bytes()
                    ui_set_language('ja' if language != 'ja' else 'en')
                    self.assertEqual(path.read_bytes(), content)
                    reopened = AnimaTaggerApp(root, tagger=SimpleNamespace())
                    self.assertEqual(reopened.load_display_settings()['values'], expected)
                    self.assertEqual(set(json.loads(content)), {'version', 'values'})
            self.assertEqual([p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()],
                             ['.anima_captioner/ui_settings.json'])

    def test_invalid_values_and_busy_job_preserve_saved_choices(self):
        with tempfile.TemporaryDirectory() as folder:
            app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
            valid = dict(ui_language='en', ui_theme='light')
            app.apply_display_settings(valid)
            path = Path(folder) / '.anima_captioner/ui_settings.json'
            before = path.read_bytes()
            for values in ({}, {**valid, 'ui_theme': 'system'}, {**valid, 'ui_language': []},
                           {**valid, 'path': '../outside'}, {**valid, 'ui_theme': True}):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    app.apply_display_settings(values)
                self.assertEqual(path.read_bytes(), before)
            app.job['running'] = True
            with self.assertRaises(ValueError):
                app.apply_display_settings(dict(ui_language='fr', ui_theme='dark'))
            self.assertEqual(path.read_bytes(), before)

    def test_corrupt_oversize_or_future_settings_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            app = AnimaTaggerApp(folder, tagger=SimpleNamespace())
            path = Path(folder) / '.anima_captioner/ui_settings.json'
            path.parent.mkdir()
            for content in ('{', ' ' * 16385, json.dumps(dict(version=2, values={})),
                            json.dumps(dict(version=1, values=dict(ui_language='xx', ui_theme='light')))):
                with self.subTest(content=content[:40]):
                    path.write_text(content, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        app.load_display_settings()
                    with self.assertRaises(ValueError):
                        app.apply_display_settings(dict(ui_language='en', ui_theme='dark'))
                    self.assertEqual(path.read_text(encoding='utf-8'), content)

    def test_preferences_cannot_resolve_outside_selected_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            storage = root / 'storage'
            storage.mkdir()
            app = AnimaTaggerApp(storage, tagger=SimpleNamespace())
            path = storage / '.anima_captioner/ui_settings.json'
            original = Path.resolve
            def resolve(candidate, *args, **kwargs):
                return root / 'outside.json' if candidate == path else original(candidate, *args, **kwargs)
            with patch.object(Path, 'resolve', resolve):
                with self.assertRaises(ValueError):
                    app.apply_display_settings(dict(ui_language='en', ui_theme='dark'))
            self.assertFalse((root / 'outside.json').exists())


if __name__ == '__main__':
    unittest.main()
