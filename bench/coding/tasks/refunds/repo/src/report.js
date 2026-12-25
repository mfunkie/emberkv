// Totals per currency of the orders that were paid in a month such as "2026-03" (UTC).
export function monthlyReport(store, month) {
  const report = {};
  for (const event of store.events) {
    if (event.type !== "order_paid" || !event.at.startsWith(month)) continue;
    const order = store.state.orders.get(event.orderId);
    const row = (report[order.currency] ??= { orders: 0, gross: 0, net: 0, tax: 0 });
    row.orders++;
    for (const line of order.lines) {
      row.gross += line.net + line.tax;
      row.net += line.net;
      row.tax += line.tax;
    }
  }
  return report;
}
