# Conventions
- Money is always a whole number of cents. Never use fractions of a cent, not even in between.
- State changes only through events: a command checks everything first and then calls `store.append` once with one event.
  `apply` in src/store.js is the only place that changes state. Replaying `store.events` must give the same state.
- Events hold facts (amounts, not only inputs), because the pricing rules may change later. Never change an event afterwards.
- Failed commands throw `CommandError` with a code and append nothing.
- Never modify objects that a caller passes in, and never return internal state that a caller could modify.
- Times come from `store.now()`, never from `Date.now()`.
- Use function declarations at the top level, not arrow functions in constants.
