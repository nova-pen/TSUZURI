# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
import importlib.util
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import shutil
import subprocess
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'trainer' / 'trainer.py'
spec = importlib.util.spec_from_file_location('training_display_under_test', SOURCE)
t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t
spec.loader.exec_module(t)


class TrainingDisplayTests(unittest.TestCase):
    def test_regular_updates_do_not_clear_and_final_cleanup_is_scoped(self):
        from IPython.display import HTML

        class Output:
            clear = Mock()

            @contextmanager
            def use_tags(self, tags):
                yield

        output = Output()
        handle = Mock()
        with patch('IPython.display.display', return_value=handle) as display:
            panel = t.TaggedTrainingDisplay(output, 'sample-progress', HTML('initial'))
            for i in range(100):
                panel.update(HTML(t.training_progress_html(f'進捗：{i}%')))
            self.assertEqual(display.call_count, 1)
            output.clear.assert_not_called()
            html = handle.update.call_args.args[0].data
            self.assertIn('data-anima-revision="101"', html)
            self.assertIn('進捗：99%', html)
            self.assertNotIn('setInterval', html)
            panel.replace(HTML('complete'))
            output.clear.assert_called_once_with(wait=True, output_tags=['sample-progress'])
            self.assertIn('data-anima-revision="102"', display.call_args.args[0].data)

    def test_reloaded_dom_keeps_latest_panel_without_touching_details(self):
        from IPython.display import HTML
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is required for the DOM regression check')
        html = t.training_panel_html(HTML(t.training_progress_html('進捗：96.4%')), 'sample-progress', 2)
        script = html.split('<script>', 1)[1].split('</script>', 1)[0]
        result = subprocess.run(
            [node, str(Path(__file__).with_suffix('.cjs'))],
            input=json.dumps({'script': script}), text=True,
            capture_output=True, timeout=20, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_wrapped_content_keeps_escaped_metrics_and_folded_logs(self):
        from IPython.display import HTML
        content = t.training_progress_html('<script>sample</script>')
        wrapped = t.training_panel_html(HTML(content), 'sample-progress', 1)
        self.assertIn('&lt;script&gt;sample&lt;/script&gt;', wrapped)
        self.assertEqual(wrapped.count('<script>'), 1)
        details = t.training_panel_html(HTML(t.training_details_html('詳細ログ（末尾）', '<pre>sample</pre>')), 'sample-logs', 1)
        self.assertIn('詳細ログ（末尾）', details)
        self.assertIn('<summary>', details)
        self.assertNotIn('<details open', details)


if __name__ == '__main__':
    unittest.main()
