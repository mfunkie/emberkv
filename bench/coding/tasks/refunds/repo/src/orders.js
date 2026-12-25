import { CommandError } from "./errors.js";
import { priceLines } from "./pricing.js";

export function receiveStock(store, sku, qty) {
  if (!Number.isInteger(qty) || qty <= 0) throw new CommandError("BAD_QTY", "The quantity must be a positive integer");
  store.append({ type: "stock_received", sku, qty });
}

export function placeOrder(store, { currency, lines, discount = 0, taxRate = 0 }) {
  if (!lines?.length) throw new CommandError("NO_LINES", "An order needs lines");
  if (new Set(lines.map((line) => line.sku)).size < lines.length) throw new CommandError("DUPLICATE_SKU", "List each sku once");
  for (const { sku, qty } of lines) {
    if (!Number.isInteger(qty) || qty <= 0) throw new CommandError("BAD_QTY", "The quantity must be a positive integer");
    if ((store.state.stock.get(sku) ?? 0) < qty) throw new CommandError("NO_STOCK", `Not enough ${sku}`);
  }
  const orderId = `O${store.state.orders.size + 1}`;
  store.append({ type: "order_placed", orderId, currency, lines: priceLines(lines, discount, taxRate) });
  return getOrder(store, orderId);
}

function findOrder(store, orderId) {
  const order = store.state.orders.get(orderId);
  if (!order) throw new CommandError("UNKNOWN_ORDER", `There is no order ${orderId}`);
  return order;
}

export function payOrder(store, orderId) {
  if (findOrder(store, orderId).status !== "open") throw new CommandError("NOT_OPEN", "Only an open order can be paid");
  store.append({ type: "order_paid", orderId });
}

export function cancelOrder(store, orderId) {
  if (findOrder(store, orderId).status !== "open") throw new CommandError("NOT_OPEN", "Only an open order can be cancelled");
  store.append({ type: "order_cancelled", orderId });
}

export function getOrder(store, orderId) {
  return structuredClone(findOrder(store, orderId));
}
