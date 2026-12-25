import { CommandError } from "./errors.js";
function part(amount, r, q) { return Number((BigInt(amount) * BigInt(r)) / BigInt(q)); }
export function refundOrder(store, orderId, items, { key } = {}) {
  if (typeof key !== "string" || !key) throw new CommandError("BAD_KEY", "A key is required");
  if (!Array.isArray(items) || !items.length || items.some((i) => !Number.isInteger(i?.qty) || i.qty <= 0)) throw new CommandError("BAD_ITEMS", "Bad items");
  const want = new Map();
  for (const { sku, qty } of items) want.set(sku, (want.get(sku) ?? 0) + qty);
  const old = store.state.refunds.get(key);
  if (old) {
    if (old.orderId !== orderId || old.lines.length !== want.size || old.lines.some((l) => want.get(l.sku) !== l.qty)) throw new CommandError("KEY_REUSED", "Key reused");
    return structuredClone(old);
  }
  const order = store.state.orders.get(orderId);
  if (!order) throw new CommandError("UNKNOWN_ORDER", "Unknown order");
  if (order.status === "open" || order.status === "cancelled") throw new CommandError("NOT_PAID", "Not paid");
  for (const sku of want.keys()) if (!order.lines.some((l) => l.sku === sku)) throw new CommandError("UNKNOWN_SKU", "Unknown sku");
  const lines = [];
  for (const l of order.lines) {
    const qty = want.get(l.sku);
    if (!qty) continue;
    const r = l.refundedQty + qty;
    if (r > l.qty) throw new CommandError("OVER_REFUND", "Too many");
    lines.push({ sku: l.sku, qty, net: part(l.net, r, l.qty) - part(l.net, l.refundedQty, l.qty), tax: part(l.tax, r, l.qty) - part(l.tax, l.refundedQty, l.qty) });
  }
  const net = lines.reduce((a, l) => a + l.net, 0), tax = lines.reduce((a, l) => a + l.tax, 0);
  const refund = { id: `R${store.state.refunds.size + 1}`, orderId, lines, net, tax, total: net + tax };
  store.append({ type: "order_refunded", key, refund });
  return structuredClone(refund);
}
