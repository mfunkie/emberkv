# Partial refunds

Export `refundOrder(store, orderId, items, { key })` from src/refunds.js. `items` is a list of `{ sku, qty }`. It returns
`{ id, orderId, lines: [{ sku, qty, net, tax }], net, tax, total }`, with the lines in the order of the order's lines.

- Refund ids are `R1`, `R2`, … across the whole store.
- Amounts: when `r` of a line's `q` units have been refunded in all, the line's refunded net must be `floor(line.net * r / q)`, and
  the same goes for its tax. A refund pays the difference from what was refunded before. So refunding everything, in any
  number of steps, pays back exactly what the customer paid.
- The same sku may be listed more than once in `items`; the quantities are added up. An order never has two lines with one sku.
- `key` is required and makes retries safe: a second call with the same key, order and quantities (in any order, or split
  differently) returns the first refund again and changes nothing, even if the order has been fully refunded since. The same
  key with another order or other quantities is an error. Keys count for the whole store.
- Refunded units go back into stock.
- The order's status becomes `partially_refunded`, or `refunded` once every unit is refunded. A refunded or partially
  refunded order cannot be paid or cancelled.
- `getOrder` shows `refundedQty` for every line (0 if none).

Errors, checked in this order: `BAD_KEY` (not a nonempty string), `BAD_ITEMS` (not a nonempty list, or a qty that is not a positive
integer), then `KEY_REUSED`, `UNKNOWN_ORDER`, `NOT_PAID` (never paid, or cancelled), `UNKNOWN_SKU`, `OVER_REFUND`.

`monthlyReport` changes too: each currency also gets `refunds` (the total paid back). `net` and `tax` become
the amounts after refunds. A refund counts in the month in which it was made, not that of the sale, so a month can have refunds
without sales, and negative amounts. `gross` and `orders` stay about sales only.
