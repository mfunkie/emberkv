function emptyState() {
  return { orders: new Map(), stock: new Map() };
}

function addStock(state, sku, qty) {
  state.stock.set(sku, (state.stock.get(sku) ?? 0) + qty);
}

function apply(state, event) {
  switch (event.type) {
    case "stock_received":
      addStock(state, event.sku, event.qty);
      break;
    case "order_placed":
      state.orders.set(event.orderId, { id: event.orderId, currency: event.currency, lines: event.lines, status: "open" });
      for (const line of event.lines) addStock(state, line.sku, -line.qty);
      break;
    case "order_paid":
      state.orders.get(event.orderId).status = "paid";
      break;
    case "order_cancelled": {
      const order = state.orders.get(event.orderId);
      order.status = "cancelled";
      for (const line of order.lines) addStock(state, line.sku, line.qty);
      break;
    }
    default:
      throw new Error(`Unknown event ${event.type}`);
  }
}

export function createStore({ now = () => new Date(), events = [] } = {}) {
  const store = { now, events: [], state: emptyState(), append };
  function append(event) {
    const full = structuredClone({ at: now().toISOString(), ...event });
    apply(store.state, full);
    store.events.push(full);
  }
  for (const event of events) append(event);
  return store;
}
