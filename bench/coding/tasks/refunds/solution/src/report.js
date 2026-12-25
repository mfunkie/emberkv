// Totals per currency of the orders that were paid in a month such as "2026-03" (UTC).
export function monthlyReport(store, month) {
  const report = {};
  for (const event of store.events) {
    if (!event.at.startsWith(month)) continue;
    if (event.type !== "order_paid" && event.type !== "order_refunded") continue;
    const { refund } = event;
    const order = store.state.orders.get(refund ? refund.orderId : event.orderId);
    const row = (report[order.currency] ??= { orders: 0, gross: 0, refunds: 0, net: 0, tax: 0 });
    if (refund) {
      row.refunds += refund.total;
      row.net -= refund.net;
      row.tax -= refund.tax;
      continue;
    }
    row.orders++;
    for (const line of order.lines) {
      row.gross += line.net + line.tax;
      row.net += line.net;
      row.tax += line.tax;
    }
  }
  return report;
}
