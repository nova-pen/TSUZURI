# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Explicit UI messages; user data and external logs are never translated."""
from collections import OrderedDict
from html import escape as _ui_escape
import re as _ui_re
from ui_translations import UI_LANGUAGES, UI_TRANSLATIONS

_ui_language = globals().get('_ui_language', 'ja')
_ui_pairs = OrderedDict()


def ui_get_language():
    return _ui_language


def ui_set_language(language):
    global _ui_language
    if language not in UI_LANGUAGES:
        raise ValueError('Unsupported UI language')
    _ui_language = language
    return dict(ok=True, language=language)


def ui_display_settings(values):
    if (not isinstance(values, dict) or set(values) != {'ui_language', 'ui_theme'}
            or not isinstance(values['ui_language'], str) or values['ui_language'] not in UI_LANGUAGES
            or not isinstance(values['ui_theme'], str) or values['ui_theme'] not in ('light', 'dark')):
        raise ValueError(ui_text('表示設定の形式を確認してください。', 'Check the display settings format.'))
    return dict(values)


class _UIMessage(str):
    def __new__(cls, pair):
        value = super().__new__(cls, pair[_ui_language])
        value.translations = pair
        return value

    def __getnewargs__(self):
        return (self.translations,)


def _ui_message(pair):
    for value in pair.values():
        _ui_pairs[value] = pair
        _ui_pairs.move_to_end(value)
    while len(_ui_pairs) > 8192:
        _ui_pairs.popitem(last=False)
    return _UIMessage(pair)


def ui_text(ja, en, *values):
    pair = dict.fromkeys(UI_LANGUAGES, str(en))
    pair.update(UI_TRANSLATIONS.get(str(ja)+'\n'+str(en), UI_TRANSLATIONS.get(str(en), {})))
    pair.update(ja=str(ja), en=str(en))
    def render(template, language):
        def field(match):
            value = values[int(match[1])]
            if isinstance(value, _UIMessage):
                return value.translations[language]
            if isinstance(value, dict) and all(key in value for key in UI_LANGUAGES):
                return value[language]
            return str(value)
        return _ui_re.sub(r'\{(\d+)\}', field, template) if values else template
    return _ui_message({language: render(template, language) for language, template in pair.items()})


def ui_join(values, separator=''):
    pairs = [ui_pair(value) for value in values]
    return _ui_message({language: separator.join(pair[language] for pair in pairs)
                        for language in UI_LANGUAGES})


def ui_config():
    return dict(language=ui_get_language(), languages=UI_LANGUAGES, translations=UI_TRANSLATIONS)


def ui_pair(value):
    if isinstance(value, _UIMessage):
        return dict(value.translations)
    value = str(value)
    return dict(_ui_pairs.get(value, dict.fromkeys(UI_LANGUAGES, value)))


def ui_translate(value, language=None):
    return ui_pair(value)[language or _ui_language]


def ui_redact(value, redactor):
    pair = ui_pair(value)
    return _ui_message({language: redactor(text) for language, text in pair.items()})


def ui_response(data):
    """Attach pairs only to known message fields, never paths, tags or settings."""
    if not isinstance(data, dict):
        return data
    result = dict(data)
    messages = {key: ui_pair(value) for key, value in data.items()
                if key in ('message', 'phase', 'error', 'reason') and isinstance(value, str)}
    if messages:
        result['_ui_text'] = messages
    for key in ('failed', 'skipped', 'items'):
        if isinstance(data.get(key), list):
            result[key] = [ui_response(item) for item in data[key]]
    if isinstance(data.get('warnings'), list):
        result['_ui_warnings'] = [ui_pair(item) for item in data['warnings']]
    return result


def ui_html(value):
    pair = ui_pair(value)
    if len(set(pair.values())) == 1:
        return _ui_escape(str(value))
    return ''.join('<span lang="' + language + '">' + _ui_escape(text) + '</span>'
                   for language, text in pair.items())
