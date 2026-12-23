/**
 * T3178.2: Contract tests for ?specType= / ?specNgram*= URL parameter and worker request parsing.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { parseSpecNgramIntParam, parseSpecTypeParam } from "../../src/page/parameters.ts";
import { parseSpecNgramInt, parseSpecType } from "../../src/runtime/worker/request.ts";

test("T3178.2: parseSpecTypeParam handles ngram alias and explicit modes", () => {
  assert.equal(parseSpecTypeParam("ngram"), "ngram-map-k,ngram-mod");
  assert.equal(parseSpecTypeParam("ngram-map-k,ngram-mod"), "ngram-map-k,ngram-mod");
  assert.equal(parseSpecTypeParam("ngram-map-k"), "ngram-map-k");
  assert.equal(parseSpecTypeParam("ngram-mod"), "ngram-mod");
  assert.equal(parseSpecTypeParam("dflash"), "dflash");
  assert.equal(parseSpecTypeParam(""), undefined);
  assert.equal(parseSpecTypeParam("invalid"), undefined);
});

test("T3178.2: worker parseSpecType and parseSpecNgramInt validate bounds", () => {
  assert.equal(parseSpecType("ngram"), "ngram-map-k,ngram-mod");
  assert.equal(parseSpecType("ngram-mod"), "ngram-mod");
  assert.equal(parseSpecType("dflash"), "dflash");
  assert.equal(parseSpecType("unknown"), undefined);

  assert.equal(parseSpecNgramInt("4", 1, 32), 4);
  assert.equal(parseSpecNgramInt("16", 1, 128), 16);
  assert.equal(parseSpecNgramInt("0", 1, 32), undefined);
  assert.equal(parseSpecNgramInt("999", 1, 128), undefined);
  assert.equal(parseSpecNgramIntParam("4", 1, 32), 4);
  assert.equal(parseSpecNgramIntParam("-1", 1, 32), undefined);
});
