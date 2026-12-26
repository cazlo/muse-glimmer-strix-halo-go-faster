# PLAN p2: window functions (`OVER`)

## Goal

Add analytical window functions to ChronicleDB `SELECT` lists:
`func(args) OVER ([PARTITION BY ...] [ORDER BY ...])`.
A new plan node computes them over the rows that come out of `FROM`/`JOIN`/`WHERE` and projects the select list.

This plan is complete. Every design decision is made: follow it step by step, do not redesign,
do not add features it does not name. Where it names a function, a field or an error type, use exactly that.

## Rules

- Python 3.10 compatible, standard library only.
- Change only: `chronicledb/lexer.py`, `chronicledb/ast_nodes.py`, `chronicledb/parser.py`,
  `chronicledb/planner.py`, `chronicledb/executor.py`, and the new file `tests/test_window.py`.
- After every step run `python3 -m unittest discover -s tests` from the repository root. All tests must pass before
  you go on.
- Known defect of the code base, not part of this task: a `SELECT` with an aggregate but without `GROUP BY`
  (for example `SELECT COUNT(*) FROM t`) crashes. Do not fix it and do not use such queries in your tests.

## What to read

Read only this:

- `chronicledb/lexer.py`: the `KEYWORDS` set.
- `chronicledb/ast_nodes.py`: `Expr`, `FuncCallExpr`, `StarExpr`, `OrderItem`, `SelectItem`.
- `chronicledb/parser.py`: the helper methods at the top of `Parser`, `_parse_select` (the `ORDER BY` part),
  `_parse_primary` (the identifier branch that builds `FuncCallExpr`).
- `chronicledb/planner.py`: `PlanNode`, `ProjectNode`, `expr_contains_aggregate`, `Planner.plan_select`.
- `chronicledb/executor.py`: `EvalRow`, `eval_expr` (first lines: the `agg_map` lookup by `id(expr)`),
  `default_expr_name`, `collect_aggregates`, and in `Executor`: `_infer_empty_columns`, `_exec_node`,
  `_exec_project`, `_exec_aggregate` (how it calls `evaluate_aggregate`), `_exec_sort`.
- `chronicledb/functions.py`: only `is_aggregate_function` and the signature of `evaluate_aggregate`.
- `tests/test_executor.py` for the test style.

Do not read: `engine.py`, `wal.py`, `storage.py`, `mvcc.py`, `catalog.py`, `stats.py`, `migration.py`, `cli.py`,
`types.py` (you need `ParseError(message, line, col)`, `ExecutionError(message)` and `row_tuple_key(values)`,
which turns a list of values into a hashable tuple; `executor.py` imports them already).

Facts you need about the existing code:

- `Database().execute(sql)` returns a `QueryResult` with `columns` (list of names) and `rows` (list of tuples).
- `db.execute("EXPLAIN SELECT ...")` returns one row per line of the plan tree; the text of a line is `row[0]`.
  It only plans the query; it does not run it.

## Step 1: lexer and AST

`chronicledb/lexer.py`: add to `KEYWORDS`: `OVER` and `PARTITION`. They become reserved words; that is accepted.

`chronicledb/ast_nodes.py`, two frozen dataclasses placed after `OrderItem`:

- `WindowSpec`: `partition_by: List[Expr]`, `order_by: List[OrderItem]`.
- `WindowFuncExpr(Expr)`: `name: str` (upper case), `args: List[Expr]`, `spec: WindowSpec`.

A window call is its own node type, not a `FuncCallExpr`, on purpose: the existing aggregate detection looks for
`FuncCallExpr`, so `SUM(x) OVER (...)` must not be one.

Run the tests.

## Step 2: parser (`chronicledb/parser.py`)

- Move the loop that reads the `ORDER BY` items in `_parse_select` (expression, `ASC`/`DESC`, `NULLS FIRST|LAST`)
  into a new method `_parse_order_items(self) -> List[OrderItem]` and call it from `_parse_select`. The window
  clause uses the same method.
- In `_parse_primary`, where the `FuncCallExpr` is built: if the keyword `OVER` follows, parse the window with
  `self._parse_window_spec()` and return `WindowFuncExpr(name=ident.upper(), args=args, spec=spec)` instead. If
  the call had `DISTINCT`, raise `ParseError("DISTINCT is not supported in window functions", tok.line, tok.col)`.
- `_parse_window_spec(self) -> WindowSpec`: expect `(`; optional `PARTITION BY` with one or more expressions
  separated by commas (`parse_expr`); optional `ORDER BY` with `_parse_order_items()`; expect `)`.
- Decided limit: there is no frame clause. `ROWS BETWEEN ...` (or `RANGE ...`) inside `OVER (...)` is a
  `ParseError`; it needs no code, the expected `)` raises it.

Tests, in the new file `tests/test_window.py`, class `TestWindowParser`:

- `Parser("SELECT SUM(a) OVER (PARTITION BY b ORDER BY c DESC) FROM t").parse_single()`: the first item's `expr`
  is a `WindowFuncExpr` named `SUM` with one argument, one partition expression and one order item with `desc` true.
- `ROW_NUMBER() OVER ()` parses, with empty lists.
- `SUM(a) OVER (ORDER BY c ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)` and `COUNT(DISTINCT a) OVER ()` raise
  `ParseError`.

Run the tests.

## Step 3: planner (`chronicledb/planner.py`)

- New function `collect_window_exprs(expr: Optional[Expr], out: List[WindowFuncExpr]) -> None`: walks an
  expression tree the way `expr_contains_aggregate` does (the attributes `operand`, `left`, `right`, `low`, `high`,
  `pattern`, `else_expr`; the lists `args` and `items`; the pairs in `whens`). On a `WindowFuncExpr` it appends
  the node and does not go into it.
- New plan node `WindowNode(PlanNode)`: `items: List[SelectItem]`, `window_exprs: List[WindowFuncExpr]`,
  `kind: str = "Window"`, `summary()` returns `Window(functions=<number of window_exprs>, items=<number of items>)`.
  It has one child and replaces `ProjectNode`: it computes the window values and projects the select list.
- `Planner.plan_select`:
  1. At the very top: collect the window calls in `stmt.where`. If there are any, raise
     `ExecutionError("Window functions are not allowed in WHERE")`. This must happen at planning time, so it also
     fires for an empty table and under `EXPLAIN`.
  2. Collect the window calls of all select items into one list, in order.
  3. If that list is not empty and the query aggregates (`has_agg` as computed today), raise
     `ExecutionError("Window functions cannot be combined with GROUP BY, HAVING or aggregate functions")`.
  4. If the list is not empty, build `WindowNode(items=stmt.items, window_exprs=..., children=[node])` where a
     `ProjectNode` is built today. `Distinct`, `Sort` and `Limit` go on top as before, so windows are computed
     before `DISTINCT`, the outer `ORDER BY` and `LIMIT`.
- Window calls in the outer `ORDER BY`, in `GROUP BY`, `HAVING` or a join condition are not supported and get no
  special check.

Test (class `TestWindowExecution`, `setUp` with a `Database()` and a small table with rows): `EXPLAIN SELECT id,
ROW_NUMBER() OVER (ORDER BY id) FROM t` contains `Window(functions=1, items=2)`; a window call in `WHERE` raises
`ExecutionError`. (The `EXPLAIN` test passes after this step; plain execution comes in step 4.)

Run the tests.

## Step 4: executor, the row loop and the frame (`chronicledb/executor.py`)

How a value reaches the select list: `eval_expr(expr, row, agg_map)` returns `agg_map[id(expr)]` first of all when
that key exists. Window values use this: for each input row build a dict `{id(window_expr): value}` and pass it as
`agg_map`. Do not add a `WindowFuncExpr` branch to `eval_expr`; a window call met anywhere else then ends in its
existing `ExecutionError("Unsupported expression node ...")`.

- `default_expr_name`: a `WindowFuncExpr` gets the same name as a function call: `f"{expr.name.lower()}_{idx}"`.
- New module function `compare_order_keys(order_by: List[OrderItem], a: List[Any], b: List[Any]) -> int`: the body
  of the loop in `_exec_sort`'s `cmp_items` (NULL rule: `nulls_first` when given, else NULLs first under `DESC` and
  last under `ASC`; `sql_compare`; negate for `DESC`), returning 0 when all keys are equal. Make `cmp_items` call
  it and keep its tie-break by input position.
- Move the per-row loop body of `_exec_project` into a helper
  `_project_row(self, items, r, agg_map=None) -> EvalRow` (same star expansion, names and `source=r`; it passes
  `agg_map` to `eval_expr`) and call it from `_exec_project`.
- `_infer_empty_columns`: `WindowNode` is handled like `ProjectNode` (`self._infer_project_columns(plan.items, plan.children[0])`).
- `_exec_node`: branch for `WindowNode` calling `self._exec_window(node, visibility_fn)`.
- `_exec_window(self, node, visibility_fn) -> List[EvalRow]`:
  1. `inp` = rows of the child. `win_vals` = one empty dict per input row.
  2. For each `w` in `node.window_exprs`: `self._compute_window(w, inp, win_vals)`.
  3. Output: `self._project_row(node.items, r, win_vals[i])` for each input row, in input order.
- `_compute_window(self, w, rows, win_vals) -> None`:
  1. Partitions: group the row positions by `row_tuple_key(eval_expr(e, row) for e in w.spec.partition_by)`, in
     order of first appearance. NULL keys are equal to each other, so all NULLs form one partition. Without
     `PARTITION BY` there is one partition.
  2. In each partition: compute for every row its order key list `[eval_expr(o.expr, row) for o in w.spec.order_by]`
     and sort the positions with `compare_order_keys`; rows with equal keys keep their input order. Without
     `ORDER BY` the partition stays in input order.
  3. For position `k` (0-based) of the `m` sorted rows compute the value (step 5) and store it in
     `win_vals[row position][id(w)]`.
- The frame of the row at position `k` is fixed by the spec. With `ORDER BY`: the sorted rows from position 0 up
  to and including `k` (a running frame). Without `ORDER BY`: the whole partition. Decided: frames count rows, so
  rows with equal order keys do not share a frame. Put this in a helper
  `_frame_rows(self, spec, ordered_rows, k) -> List[EvalRow]`.

Run the tests.

## Step 5: executor, the functions

Value of the window call `w` for position `k` in its sorted partition:

| `w.name` | Arguments | Value |
| --- | --- | --- |
| `ROW_NUMBER` | none | `k + 1` |
| `RANK` | none | 1 + the number of rows before the first row whose order keys equal this row's (`1, 1, 3`) |
| `DENSE_RANK` | none | as `RANK` but without gaps (`1, 1, 2`) |
| `LAG` | `expr [, offset [, default]]` | `expr` evaluated on the row at `k - offset`; `default` when that is outside the partition |
| `LEAD` | same | same with `k + offset` |
| `FIRST_VALUE` | `expr` | `expr` on the first row of the frame |
| `LAST_VALUE` | `expr` | `expr` on the last row of the frame (with `ORDER BY` that is the current row) |
| any name with `is_aggregate_function(name)` true | one | `evaluate_aggregate(name, values, distinct=False, is_star=...)` over the frame rows |
| anything else | | `ExecutionError(f"Unknown window function: {w.name}")` |

- Rows with equal order keys are peers (`compare_order_keys(...) == 0`). Without `ORDER BY` all rows of a partition
  are peers: `RANK` and `DENSE_RANK` are 1 for all, `ROW_NUMBER` follows input order.
- `LAG`/`LEAD`: `offset` defaults to 1 and `default` to `NULL`; both are evaluated on the current row. `offset`
  must be an `int` (not `bool`) and not negative, else `ExecutionError`. They ignore the frame.
- Aggregates: the values are the argument evaluated on each frame row; for `COUNT(*)` (the argument is a
  `StarExpr`) pass a list of ones and `is_star=True`, as `_exec_aggregate` does. NULL values are skipped by
  `evaluate_aggregate`; a frame with no non-NULL value gives 0 for `COUNT(expr)` and `NULL` for the others.
- Wrong number of arguments (any for the ranking functions; not 1 to 3 for `LAG`/`LEAD`; not exactly 1 for the
  rest): `ExecutionError`.

Tests (class `TestWindowExecution`), each with exact expected rows:

- `ROW_NUMBER`, `RANK`, `DENSE_RANK` over a partition with a tie;
- a running `SUM` and a running `COUNT(*)` (with `ORDER BY`), and a `COUNT(*)` over the whole partition (without);
- `LAG` and `LEAD` with offset and default, `FIRST_VALUE`, and `LAST_VALUE` with and without `ORDER BY`;
- a window call inside arithmetic: `amount - AVG(amount) OVER (PARTITION BY dept)`;
- two window calls with different specs in one `SELECT`, with an outer `ORDER BY` on another column;
- `PARTITION BY` on a column that holds NULLs;
- a window call together with `GROUP BY` raises `ExecutionError`; `NTILE(2) OVER ()` raises `ExecutionError`.

Run the tests.

## Definition of done

- `python3 -m unittest discover -s tests -v` passes: the 21 old tests and your new ones.
- Only the five source files and `tests/test_window.py` are changed.
- Final message: the files you changed and the last lines of the test output.
