// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Novapen
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {script} = JSON.parse(fs.readFileSync(0, 'utf8'));

function frontend() {
  const nodes = [];
  const observers = [];
  let changed = false;
  const context = {
    window: {},
    document: {
      body: {},
      querySelectorAll(selector) {
        assert.equal(selector, '[data-anima-training-panel]');
        return nodes.filter(node => node.connected && node.tag);
      }
    },
    MutationObserver: class {
      constructor(callback) { this.callback = callback; observers.push(this); }
      observe(target, options) {
        assert.equal(target, context.document.body);
        assert.equal(options.childList, true);
        assert.equal(options.subtree, true);
      }
    }
  };
  const add = (tag, revision, text='') => {
    const node = {
      tag, revision, text, connected: true, open: false,
      getAttribute(name) {
        return name === 'data-anima-training-panel' ? this.tag : String(this.revision);
      },
      remove() { this.connected = false; changed = true; }
    };
    nodes.push(node); changed = true;
    return node;
  };
  const flush = () => {
    let turns = 0;
    while (changed) {
      assert.ok(++turns < 5, 'Observer must settle rather than loop');
      changed = false;
      observers.forEach(observer => observer.callback());
    }
  };
  return {add, flush, run: () => vm.runInNewContext(script, context), observers,
    visible: tag => nodes.filter(node => node.connected && node.tag === tag)};
}

for (let reload = 0; reload < 3; reload++) {
  const page = frontend();
  const details = page.add('sample-details', 1, 'settings'); details.open = true;
  const logs = page.add('sample-logs', 1, '');
  const unrelated = page.add('another-run-progress', 1, 'other run');
  const plain = page.add(null, 0, 'unrelated output');
  page.add('sample-progress', 10, 'old snapshot');
  page.run(); page.flush();
  for (let revision = 11; revision <= 110; revision++) {
    // Reconnection can append instead of replacing an output with a lost display ID.
    const latest = page.add('sample-progress', revision, `progress ${revision}`);
    if (revision % 2) page.run();
    page.flush();
    assert.deepEqual(page.visible('sample-progress'), [latest]);
    assert.ok(details.connected && details.open && logs.connected && unrelated.connected && plain.connected);
  }
  // A late replay of stale HTML must not replace newer progress.
  const latest = page.visible('sample-progress')[0];
  page.add('sample-progress', 10, 'late stale replay'); page.run(); page.flush();
  assert.deepEqual(page.visible('sample-progress'), [latest]);
  const terminal = page.add('sample-progress', 111, 'complete'); page.flush();
  assert.deepEqual(page.visible('sample-progress'), [terminal]);
  assert.equal(page.observers.length, 1);
}
console.log('PASS: replay, repeated reconnects, late snapshots, terminal output, and unrelated panels');
