// Splits an amount in proportion to the weights. The cents left over go to the largest remainders,
// and to the earliest of equal ones, so that the parts always add up to the amount.
export function allocate(amount, weights) {
  const sum = weights.reduce((a, b) => a + b, 0);
  if (sum === 0) return weights.map(() => 0);
  const parts = weights.map((weight, index) => ({ index, share: Math.floor((amount * weight) / sum), rest: (amount * weight) % sum }));
  let left = amount - parts.reduce((a, part) => a + part.share, 0);
  for (const part of [...parts].sort((a, b) => b.rest - a.rest || a.index - b.index)) {
    if (left-- <= 0) break;
    part.share++;
  }
  return parts.map((part) => part.share);
}

// taxRate is in basis points: 825 means 8.25 %.
export function priceLines(lines, discount, taxRate) {
  const gross = lines.map((line) => line.qty * line.unitPrice);
  const cuts = allocate(discount, gross);
  return lines.map((line, i) => {
    const net = gross[i] - cuts[i];
    return { ...line, net, tax: Math.floor((net * taxRate + 5000) / 10000) };
  });
}
