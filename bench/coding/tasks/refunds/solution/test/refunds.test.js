import test from "node:test";
import assert from "node:assert/strict";
import { createStore } from "../src/store.js";
import { refundOrder } from "../src/refunds.js";
test("needs a key", () => { assert.throws(() => refundOrder(createStore(), "O1", [{ sku: "a", qty: 1 }], {}), { code: "BAD_KEY" }); });
