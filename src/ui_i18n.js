/* SPDX-License-Identifier: GPL-3.0-only; Copyright (C) 2026 Novapen. */
const I18N = (() => {
  const languages = CONFIG.languages || {ja:'日本語',en:'English'};
  const catalog = CONFIG.translations || {};
  let language = Object.hasOwn(languages, CONFIG.language) ? CONFIG.language : 'ja';
  const bindings = new Map();
  const messages = new Map();
  const pair = (ja, en, ...values) => Object.fromEntries(Object.keys(languages).map(code => [code,
      String(code==='ja'?ja:code==='en'?en:(catalog[ja+'\n'+en]??catalog[en])?.[code]??en).replace(/\{(\d+)\}/g, (field,index) =>
        index<values.length ? String(values[index] ?? '') : field)]));
  const tr = (ja, en, ...values) => {
    const result=pair(ja,en,...values);
    for (const value of Object.values(result)) messages.set(value, result);
    while (messages.size > 8192) messages.delete(messages.keys().next().value);
    return result[language];
  };
  const localized = (value, code) => messages.get(String(value))?.[code] ?? String(value ?? '');
  const remote = value => localized(value, language);
  function accept(data) {
    if (!data || typeof data !== 'object') return;
    for (const pair of [...Object.values(data._ui_text || {}), ...(data._ui_warnings || [])]) {
      if (typeof pair?.ja !== 'string' || typeof pair?.en !== 'string') continue;
      for (const value of Object.values(pair)) messages.set(value, pair);
    }
    while (messages.size > 8192) messages.delete(messages.keys().next().value);
    for (const key of ['failed', 'skipped', 'items']) for (const item of data[key] || []) accept(item);
  }
  function bind(node, render, attribute) {
    if (!bindings.has(node)) bindings.set(node, new Map());
    bindings.get(node).set(attribute || 'textContent', render);
    if (attribute) node.setAttribute(attribute, render()); else node.textContent = render();
  }
  function text(node, render) { bind(node, typeof render === 'function' ? () => remote(render()) : () => remote(render)); }
  function refresh() {
    document.documentElement.lang = language;
    for (const node of document.querySelectorAll('[data-i18n-ja]'))
      node.textContent = node.getAttribute('data-i18n-'+language) ?? tr(node.getAttribute('data-i18n-ja'),node.getAttribute('data-i18n-en'));
    for (const node of document.querySelectorAll('[data-i18n-placeholder-ja]'))
      node.setAttribute('placeholder', node.getAttribute('data-i18n-placeholder-'+language) ?? tr(node.getAttribute('data-i18n-placeholder-ja'),node.getAttribute('data-i18n-placeholder-en')));
    for (const node of document.querySelectorAll('[data-i18n-aria-ja]'))
      node.setAttribute('aria-label', node.getAttribute('data-i18n-aria-'+language) ?? tr(node.getAttribute('data-i18n-aria-ja'),node.getAttribute('data-i18n-aria-en')));
    for (const [node, entries] of bindings) {
      if (node.isConnected === false) { bindings.delete(node); continue; }
      for (const [attribute, render] of entries)
        if (attribute === 'textContent') node.textContent = render(); else node.setAttribute(attribute, render());
    }
  }
  async function connect(change) {
    const select = document.getElementById('uiLanguage');
    select.replaceChildren();
    for (const [code,name] of Object.entries(languages)) {
      const option=document.createElement('option');option.value=code;option.textContent=name;select.append(option);
    }
    select.value = language;
    select.onchange = async () => {
      const previous = language;
      select.disabled = true;
      try {
        await change(select.value);
        language = select.value; text(document.getElementById('languageStatus'), ''); refresh();
      } catch (error) {
        select.value = previous;
        text(document.getElementById('languageStatus'), () => remote(error.message));
      } finally { select.disabled = false; }
    };
    refresh();
  }
  return {tr, pair, remote, text, bind, accept, refresh, connect, unbind: node => bindings.delete(node), get language() {return language;}};
})();
