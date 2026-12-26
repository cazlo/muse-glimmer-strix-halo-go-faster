# PLAN p1: common table expressions (`WITH`) and derived tables

## Goal

Add non-recursive common table expressions to ChronicleDB,
`WITH name [(col, ...)] AS (SELECT ...) [, ...] SELECT ...`, and derived tables, `FROM (SELECT ...) [AS] alias`.
Both are planned as a sub-plan that the query around them scans like a table, under the same transaction snapshot.

This plan is complete. Every design decision is made: follow it step by step, do not redesign,
do not add features it does not name. Where it names a function, a field or an error type, use exactly that.

## Rules

- Python 3.10 compatible, standard library only.
- Change only: `chronicledb/ast_nodes.py`, `chronicledb/parser.py`, `chronicledb/planner.py`,
  `chronicledb/executor.py`, and the new file `tests/test_cte.py`.
- After every step run `python3 -m unittest discover -s tests` from the repository root. All tests must pass before
  you go on.
- Known defect of the code base, not part of this task: a `SELECT` with an aggregate but without `GROUP BY`
  (for example `SELECT COUNT(*) FROM t`) crashes. Do not fix it and do not use such queries in your tests;
  aggregates with `GROUP BY` work.

## What to read

Read only this:

- `chronicledb/ast_nodes.py`: `TableRef`, `SelectStmt`.
- `chronicledb/parser.py`: the helper methods at the top of `Parser` (`_cur`, `_match_kw`, `_expect_kw`,
  `_match_kind`, `_expect_kind`, `_expect_ident`), `parse_statement`, `_parse_select`, `_parse_table_ref`.
- `chronicledb/planner.py`: `PlanNode`, `SeqScanNode`, `FilterNode`, `combine_conjuncts`, and in `Planner`:
  `plan_select`, `_plan_single_table_scan`, `_plan_joins`.
- `chronicledb/executor.py`: `EvalRow`, and in `Executor`: `execute`, `_infer_empty_columns`, `_exec_node`,
  `_exec_seq_scan`.
- `tests/test_executor.py` for the test style.

Do not read: `wal.py`, `storage.py`, `mvcc.py`, `catalog.py`, `functions.py`, `stats.py`, `migration.py`,
`cli.py`, `lexer.py` (`WITH` and `AS` are keywords already), `types.py` (you need only
`ParseError(message, line, col)` and `ExecutionError(message)` from `chronicledb.types`), `engine.py`
(it needs no change: `Database.execute` already sends every `SelectStmt`, and `EXPLAIN` of one, through
`Planner.plan_select` and `Executor.execute` with one visibility function for the whole plan).

Facts you need about the existing code:

- `Database().execute(sql, tx=None)` returns a `QueryResult` with `columns` (list of names) and `rows` (list of
  tuples). `tx = db.begin_transaction()` opens a transaction, `db.execute(sql, tx=tx)` runs in it,
  `db.rollback_transaction(tx)` ends it.
- `db.execute("EXPLAIN SELECT ...")` returns one row per line of the plan tree; the text of a line is `row[0]`.
  It only plans the query; it does not run it.
- `parser.py` imports `TokenKind` already; the kinds you need are `LPAREN`, `RPAREN`, `COMMA` and `IDENT`.

## Step 1: AST (`chronicledb/ast_nodes.py`)

- Add a frozen dataclass `CteDef`, placed just before `SelectStmt`:
  - `name: str`
  - `columns: Optional[List[str]]`: the column list in parentheses after the name, `None` when there is none
  - `query: SelectStmt`: the body
- Add one field at the end of `SelectStmt`: `ctes: List[CteDef] = field(default_factory=list)`.
- Add one field at the end of `TableRef`: `subquery: Optional[SelectStmt] = None`. It is set for a derived table
  only; then `name` and `alias` both hold the alias.

Run the tests.

## Step 2: parser (`chronicledb/parser.py`)

- In `parse_statement`: when the keyword is `WITH`, return `self._parse_with()`.
- New method `_parse_with(self) -> SelectStmt`:
  1. Expect `WITH`.
  2. Loop over the CTE definitions, separated by commas. For each one:
     - remember the current token, then read the name with `_expect_ident()`;
     - if a CTE of the same name (compared in lower case) was already read in this `WITH`, raise
       `ParseError(f"Duplicate CTE name {name!r}", tok.line, tok.col)`;
     - if a `(` follows directly, read one or more identifiers separated by commas, then `)`: the column list;
     - expect `AS`, expect `(`, parse the body with `self._parse_select()`, expect `)`;
     - append `CteDef(name, columns, query)`.
  3. Parse the main query with `self._parse_select()`. It raises `ParseError` by itself when the next keyword is
     not `SELECT`, so `WITH ... INSERT` is a `ParseError`.
  4. `SelectStmt` is frozen: return a copy of the main statement with the CTE list set, using
     `dataclasses.replace(main, ctes=ctes)`.
- Decided limits: a body is a plain `SELECT` (no `WITH` inside the parentheses); there is no `RECURSIVE`.
  Neither needs code: both end in a `ParseError` from the existing helpers.
- `EXPLAIN WITH ...` needs no code: `EXPLAIN` calls `parse_statement`.
- Derived tables, in `_parse_table_ref` (it serves `FROM` and every `JOIN`): if the current token is `(`, consume
  it, parse the query with `self._parse_select()`, expect `)`, skip an optional `AS`, and read the alias with
  `_expect_ident()`. The alias is required: without one that helper raises `ParseError`. Return
  `TableRef(name=alias, alias=alias, subquery=query)`. Otherwise the method works as today.

Tests, in the new file `tests/test_cte.py`, class `TestCteParser`:

- `Parser("WITH a AS (SELECT 1 AS x), b (y) AS (SELECT x FROM a) SELECT y FROM b").parse_single()` is a
  `SelectStmt` with two CTEs, names `a` and `b`, `columns` `None` and `["y"]`.
- A duplicate name (`WITH a AS (...), A AS (...) SELECT ...`) raises `ParseError`.
- `WITH a AS SELECT 1 SELECT 2` (no parentheses) raises `ParseError`.
- `SELECT d.x FROM (SELECT 1 AS x) AS d` and the same without `AS`: `from_table.subquery` is a `SelectStmt` and
  `from_table.name == from_table.alias == "d"`. `SELECT x FROM (SELECT 1 AS x)` (no alias) raises `ParseError`.

Run the tests.

## Step 3: planner (`chronicledb/planner.py`)

- New plan node `CteScanNode(PlanNode)`, a dataclass like `SeqScanNode`:
  - `cte_name: str = ""`, `alias: str = ""`, `columns: Optional[List[str]] = None`, `derived: bool = False`,
    `kind: str = "CTEScan"`
  - `children` holds exactly one node: the plan of the CTE body or of the derived table's query
  - `summary()` returns `SubqueryScan(<alias>)` when `derived` is true; else `CTEScan(<cte_name>)`, or
    `CTEScan(<cte_name> AS <alias>)` when the alias differs from the name (compare in lower case, as
    `SeqScanNode.summary` does)
- The CTE environment is a dict from the lower-case CTE name to a pair `(CteDef, PlanNode)`.
- `plan_select` gets a second parameter: `plan_select(self, stmt, cte_env=None)`. At its start:
  1. `env = dict(cte_env or {})`, a copy, so that a body never changes the environment of the query around it.
  2. For each `cte` in `stmt.ctes`, in order: plan its body with `self.plan_select(cte.query, env)`, then store
     `env[cte.name.lower()] = (cte, plan)`.

  This order decides the name rules: a later CTE sees the earlier ones; a body does not see its own name, so
  inside `WITH sales AS (SELECT ... FROM sales)` the inner `sales` is the base table; for the main query and for
  later CTEs a CTE hides a base table of the same name.
- Pass `env` on: `_plan_single_table_scan(tref, conjuncts, env)` and `_plan_joins(left_ref, joins, conjuncts, env)`
  get it as a new last parameter.
- New helper `_cte_scan(self, tref, env) -> Optional[CteScanNode]`, checking in this order:
  1. `tref.subquery is not None` (a derived table): plan it with `self.plan_select(tref.subquery, env)`, so it
     sees the CTEs of the query around it, and return
     `CteScanNode(cte_name=tref.name, alias=tref.name, derived=True, children=[plan])`.
  2. `tref.name.lower()` is in `env`: return
     `CteScanNode(cte_name=cte.name, alias=tref.alias or tref.name, columns=cte.columns, children=[plan])`.
  3. Otherwise `None`.

  Several scan nodes may share one body plan object; plans are never modified.
- `_plan_single_table_scan`: call `_cte_scan` first. When it returns a node: wrap it in
  `FilterNode(predicate=combine_conjuncts(conjuncts), children=[node])` if there are conjuncts, and return it.
  No catalog lookup and no index choice for a CTE or a derived table.
- `_plan_joins`: for the left table and for each joined table, use the `_cte_scan` node when there is one;
  otherwise keep the existing lines (catalog check and `SeqScanNode`). Nothing else changes there.
- Decided: every reference to a CTE runs the body plan again; there is no cache.
- A table that does not exist inside a body raises `CatalogError` at planning time, as it does today for a plain
  query, also when the CTE is never used.

Test (class `TestCteExecution`, with a `setUp` that makes a `Database()` and a small table with rows):

- `EXPLAIN WITH c AS (SELECT id FROM t) SELECT id FROM c x`: the plan lines, joined, contain `CTEScan(c AS x)`.
- `EXPLAIN SELECT d.id FROM (SELECT id FROM t) d`: they contain `SubqueryScan(d)`.

Run the tests.

## Step 4: executor (`chronicledb/executor.py`)

- Import `CteScanNode`. In `_exec_node` add a branch that returns `self._exec_cte_scan(node, visibility_fn)`.
- New method `_exec_cte_scan(self, node, visibility_fn) -> List[EvalRow]`:
  1. Run the child with the same `visibility_fn`: `rows = self._exec_node(node.children[0], visibility_fn)`.
     That is all the snapshot handling there is.
  2. The body's column names: the second element of each pair in `rows[0].columns` when there are rows, else
     `self._infer_empty_columns(node.children[0])`.
  3. When `node.columns` is not `None`: if its length differs from the number of body columns, raise
     `ExecutionError(f"CTE {node.cte_name!r} has {n} columns but {m} column aliases")`. Raise it also when the
     body returned no rows. Otherwise the names are `node.columns`.
  4. Return, for each row, a new `EvalRow` with `columns=[(node.alias, name), ...]`, `values=list(r.values)` and
     `source` left `None`. Because `source` is `None`, columns of the tables inside the body that the body did not
     select cannot be reached from outside: `WITH c AS (SELECT id FROM t) SELECT other FROM c` raises the usual
     `ExecutionError` for an unknown column.
- `_infer_empty_columns`: add a case for `CteScanNode`: `list(node.columns)` when the node has a column list, else
  the result for its child.
- The column-count check runs when the scan runs, so `EXPLAIN` of a mismatched CTE does not raise.
- A derived table needs nothing more here: it is the same node with `columns` `None` and its alias.

Tests (class `TestCteExecution`):

- one CTE with `GROUP BY` and an aggregate, read by the main query with `ORDER BY`;
- two chained CTEs, the second with a column list and a `WHERE` on the first;
- a CTE named like its base table, joined to itself under two aliases (`FROM sales s1 JOIN sales s2 ON s1.id < s2.id`);
  afterwards a plain `SELECT` on the base table still sees all rows;
- a CTE joined to a base table;
- column list of the wrong length raises `ExecutionError`, also when the body returns no rows;
- an empty body with a column list: `SELECT * FROM c` returns no rows and `QueryResult.columns` equals the list;
- selecting a column that the body did not select raises `ExecutionError`;
- a derived table with `GROUP BY`, filtered by the outer `WHERE` and sorted (`FROM (SELECT ...) AS d WHERE d.total > ...`);
- a base table joined to a derived table; a derived table inside a derived table; a derived table that reads a CTE
  of the same statement;
- snapshot: inside `tx = db.begin_transaction()` insert a row, then a `WITH` query run with `tx=tx` sees it and
  the same query without `tx` does not; end with `db.rollback_transaction(tx)`.

Run the tests.

## Decided behaviour, in one table

| Case | Result |
| --- | --- |
| Two CTEs of the same name in one `WITH` (case-insensitive) | `ParseError` |
| Column list of the wrong length | `ExecutionError` when the query runs |
| CTE named like a base table | hides it in the main query and in later CTEs, not in its own body |
| CTE used several times, also joined to itself | allowed; the body runs once per reference |
| Output column names of a CTE | the body's output names, or the column list when given |
| Qualified reference | `alias.col` when the reference has an alias, else `ctename.col`; bare `col` also works |
| `WITH` before anything but `SELECT`, `WITH` inside a body, `RECURSIVE` | `ParseError` |
| Derived table without an alias | `ParseError` |
| Derived table: columns | the query's output names, reached as `alias.col` or bare `col`; nothing else of its inner tables |
| Derived table inside a `WITH` query | sees the CTEs of that query |
| Derived table in `EXPLAIN` | a line `SubqueryScan(<alias>)` with the query's plan below it |
| Unknown table in a body | `CatalogError` at planning time |

## Definition of done

- `python3 -m unittest discover -s tests -v` passes: the 21 old tests and your new ones.
- Only the four source files and `tests/test_cte.py` are changed.
- Final message: the files you changed and the last lines of the test output.
