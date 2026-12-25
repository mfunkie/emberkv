# Spreadsheet engine

`Sheet.set(cell, text)` stores text in a cell; `Sheet.get(cell)` returns its current value.
Cell names are a column (`A` to `ZZ`) and a row from 1, and ignore case (`a1` is `A1`).

## Cell text
- `""` clears the cell. `get` of an empty cell returns `None`.
- Text starting with `=` is a formula. Text that Python's `float()` accepts is a number. Anything else is a string.
- `get` returns a float (or int) for numbers, `str`, `bool`, `None`, or a `CellError`.
- `set` never raises for a bad formula: the cell's value is `CellError("#PARSE!")`.

## Formulas
Spaces between tokens are ignored. Values are numbers (`2`, `.5`, `1.25`), strings (`"a"`, with `""` for a quote
inside), `TRUE`, `FALSE`, cell references, function calls and parentheses. Operators, from loosest to tightest:

1. `=` `<>` `<` `<=` `>` `>=` (left to right)
2. `&` (joins text)
3. `+` `-`
4. `*` `/`
5. unary `-`
6. `^` (right to left; `-2^2` is -4, `2^-1` is 0.5, `2^3^2` is 512)

A formula that refers directly to an empty cell (`=A1`) has the value 0.

- Arithmetic: an empty cell is 0, `TRUE` is 1, `FALSE` is 0, and any string is `#VALUE!`, even `"5"`.
  Division by zero, and zero to a negative power, is `#DIV/0!`. A power with no real result is `#VALUE!`.
- `&`: an empty cell is `""`, booleans are `TRUE`/`FALSE`, and whole numbers have no decimal point (`1&"x"` is `1x`).
- Comparison: strings compare ignoring case. An empty cell acts as 0 beside a number, `""` beside a string, `FALSE`
  beside a boolean, and equals another empty cell. For values of different types (number, string, boolean), `=` is
  `FALSE`, `<>` is `TRUE`, and the others are `#VALUE!`.
- Errors spread: an operator with an error operand gives that error, the left one first.

## Functions (names ignore case)
- `SUM`, `AVERAGE`, `MIN`, `MAX`, `COUNT` take one or more arguments, each an expression or a range such as `A1:B3`.
  Corners may come in any order (`B3:A1`). In ranges, only numbers count: strings, booleans and empty cells are skipped.
  Other arguments follow the arithmetic rules, and an empty cell counts as 0. (`COUNT` counts the numbers used.) The
  first error, in argument order and row by row within a range, is the result, for `COUNT` too.
  With no numbers, `AVERAGE` is `#DIV/0!`, and the others are 0.
- `IF(test, a, b)`: `b` is optional and defaults to `FALSE`. A number tests true unless it is 0; an empty cell is false;
  a string is `#VALUE!`. An error in the branch that is not chosen has no effect.
- `IFERROR(x, fallback)`.
- An unknown function is `#NAME?` (an error value like any other). The wrong number of arguments is `#PARSE!` for the
  whole cell. A range anywhere except as a direct argument of the five functions above is also `#PARSE!`.

## Cycles
A cell is in a cycle if following the references in formulas can lead back to it. All references count, also those in a
branch of `IF` that is not chosen, and every cell of a range. A cell in a cycle always has the value `#CYCLE!`,
even if its formula uses `IFERROR`. A cell outside the cycle that refers to it sees an ordinary `#CYCLE!` error, which
`IFERROR` can catch. Breaking the cycle brings the values back.

## Size
Chains of 20,000 cells that each refer to the previous one must work, as must sheets where many cells share the
same inputs. Reading 20,000 cells after one change should take a few seconds at most.
