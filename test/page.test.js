// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const text = (f) => fs.readFileSync(new URL('../' + f, import.meta.url), 'utf8');
test('the page has every element that the script looks up by name', () => {
  const page = text('index.html'),
    asked = [...new Set([...text('src/main.js').matchAll(/\$\('([^']+)'\)/g)].map((m) => m[1]))];
  assert.ok(asked.length > 10);
  for (const id of asked) assert.equal(page.split(`id="${id}"`).length, 2, `id "${id}" should be in index.html once`);
});
