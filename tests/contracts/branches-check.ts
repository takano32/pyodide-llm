/**
 * Contract test for BranchSession (< 1/2 >), system prompt templates, and DOM hooks (T949.3).
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const memStorage = new Map<string, string>();
(globalThis as Record<string, unknown>).localStorage = {
  getItem: (k: string) => memStorage.get(k) ?? null,
  setItem: (k: string, v: string) => {
    memStorage.set(k, v);
  },
  removeItem: (k: string) => {
    memStorage.delete(k);
  },
};

import {
  BranchSession,
  DEFAULT_SYSTEM_TEMPLATES,
  deleteCustomTemplate,
  loadSystemTemplates,
  saveCustomTemplate,
} from "../../src/page/branches.ts";

// 1. BranchSession edit/regenerate & < 1/2 > navigation
const session = new BranchSession();
const u1 = session.addMessage(null, "user", "First prompt");
const a1 = session.addMessage(u1.id, "assistant", "First reply");
const a2 = session.editOrRegenerate(a1.id, "Second reply");

assert.deepEqual(session.getSiblingInfo(a2.id), { index: 2, total: 2 });
assert.deepEqual(
  session.getActivePath().map((n) => n.content),
  ["First prompt", "Second reply"],
);

session.switchSibling(a2.id, -1);
assert.deepEqual(session.getSiblingInfo(a1.id), { index: 1, total: 2 });
assert.deepEqual(
  session.getActivePath().map((n) => n.content),
  ["First prompt", "First reply"],
);

// 2. Built-in + custom system prompt templates CRUD
assert.ok(DEFAULT_SYSTEM_TEMPLATES.length >= 3);
const afterSave = saveCustomTemplate("SQL Helper", "Write optimized PostgreSQL queries.");
const created = afterSave.find((t) => t.name === "SQL Helper");
assert.ok(created, "Custom template should be saved");
assert.ok(loadSystemTemplates().some((t) => t.name === "SQL Helper"));

const afterDelete = deleteCustomTemplate(created.id);
assert.equal(
  afterDelete.some((t) => t.id === created.id),
  false,
);

// 3. Required DOM hooks in index.html
const html = readFileSync("index.html", "utf-8");
for (const id of [
  "template-select",
  "template-name",
  "template-save",
  "template-delete",
  "branch-bar",
  "branch-edit-btn",
  "branch-regen-btn",
  "branch-prev-btn",
  "branch-counter",
  "branch-next-btn",
]) {
  assert.ok(html.includes(`id="${id}"`), `Missing #${id} in index.html`);
}

console.log("branches-check: ok");
