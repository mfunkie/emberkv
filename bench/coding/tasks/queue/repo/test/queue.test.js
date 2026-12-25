import test from "node:test";
import assert from "node:assert/strict";
import { Queue } from "../queue.js";

test("returns the result of a job", async () => {
  const queue = new Queue();
  assert.equal(await queue.add(async () => 42), 42);
});

test("rejects when a job fails", async () => {
  const queue = new Queue();
  await assert.rejects(queue.add(async () => { throw new Error("no"); }), /no/);
});
