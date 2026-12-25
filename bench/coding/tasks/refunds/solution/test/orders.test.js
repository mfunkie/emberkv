import test from "node:test";
import assert from "node:assert/strict";
import { createStore } from "../src/store.js";
import { cancelOrder, getOrder, payOrder, placeOrder, receiveStock } from "../src/orders.js";
import { monthlyReport } from "../src/report.js";

function shop() {
  const store = createStore({ now: () => new Date("2026-03-05T12:00:00Z") });
  receiveStock(store, "pen", 10);
  receiveStock(store, "pad", 10);
  return store;
}

test("splits the discount over the lines and adds tax", () => {
  const store = shop();
  const order = placeOrder(store, { currency: "USD", discount: 100, taxRate: 825, lines: [{ sku: "pen", qty: 3, unitPrice: 199 }, { sku: "pad", qty: 1, unitPrice: 450 }] });
  assert.deepEqual(order.lines.map((line) => [line.net, line.tax]), [[540, 45], [407, 34]]);
  assert.equal(store.state.stock.get("pen"), 7);
});

test("cancelling returns the stock", () => {
  const store = shop();
  const { id } = placeOrder(store, { currency: "USD", lines: [{ sku: "pen", qty: 4, unitPrice: 100 }] });
  cancelOrder(store, id);
  assert.equal(store.state.stock.get("pen"), 10);
  assert.throws(() => payOrder(store, id), { code: "NOT_OPEN" });
  assert.equal(getOrder(store, id).status, "cancelled");
});

test("reports paid orders", () => {
  const store = shop();
  const { id } = placeOrder(store, { currency: "USD", taxRate: 1000, lines: [{ sku: "pen", qty: 2, unitPrice: 100 }] });
  payOrder(store, id);
  const { USD } = monthlyReport(store, "2026-03");
  assert.equal(USD.orders, 1);
  assert.equal(USD.gross, 220);
  assert.deepEqual(monthlyReport(store, "2026-04"), {});
});
