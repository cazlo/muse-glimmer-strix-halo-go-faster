# PLAN p4: materialized views

## Goal

Add materialized views to ChronicleDB: `CREATE MATERIALIZED VIEW name AS SELECT ...`,
`REFRESH MATERIALIZED VIEW name` and `DROP MATERIALIZED VIEW name`. A view stores the rows of its query, can be
read like a table, becomes stale when a base table changes, and survives a restart.

This plan is complete. Every design decision is made: follow it step by step, do not redesign,
do not add features it does not name. Where it names a function, a field or an error type, use exactly that.

## Rules

- Python 3.10 compatible, standard library only.
- Change only: `chronicledb/lexer.py`, `chronicledb/ast_nodes.py`, `chronicledb/parser.py`,
  `chronicledb/storage.py`, `chronicledb/catalog.py`, `chronicledb/engine.py`, and the new file
  `tests/test_matview.py`.
- After every step run `python3 -m unittest discover -s tests` from the repository root. All tests must pass before
  you go on.
- Known defect of the code base, not part of this task: a `SELECT` with an aggregate but without `GROUP BY`
  (for example `SELECT COUNT(*) FROM t`) crashes. Do not fix it and do not use such queries in your tests or view
  definitions; aggregates with `GROUP BY` work.

## What to read

Read only this:

- `chronicledb/lexer.py`: the `KEYWORDS` set and `Token` (`line` and `col` are 1-based).
- `chronicledb/ast_nodes.py`: `SelectStmt`, `TableRef`, `JoinClause`, `DropTableStmt`.
- `chronicledb/parser.py`: the helper methods at the top of `Parser`, `parse_statement`, `_parse_create` (its
  first lines), `_parse_drop`, the signature of `_parse_select`.
- `chronicledb/storage.py`: `RowVersion`, and in `TableStore`: `__init__`, `allocate_row_id`, `add_version`,
  `row_version_count`; `SecondaryIndex.clear`.
- `chronicledb/catalog.py`: `register_schema`, `drop_table`, `get_table`, `has_table`.
- `chronicledb/types.py`: `DataType`, `ColumnDef`, `Schema` (its fields, `to_dict`, `from_dict`), and the error
  classes `CatalogError`, `ConstraintError`, `ExecutionError`.
- `chronicledb/engine.py`: all of it.
- `tests/test_engine_e2e.py` (the restart test) for the test style.

Do not read: `planner.py`, `executor.py`, `mvcc.py`, `wal.py`, `functions.py`, `stats.py`, `migration.py`, `cli.py`.

Facts you need from those files:

- `wal.py`: `self.wal.append(tx_id, kind, payload)` and the kinds `WalRecordKind.EXT_DDL` and
  `WalRecordKind.DROP_TABLE`, which exist already. The payload is a JSON dict; records with `tx_id` 0 are always
  replayed on restart, in log order, through `Database._replay_record`.
- `mvcc.py`: `self.tx_mgr.begin(read_only=..., autocommit=...)` returns a `Transaction`; `self.tx_mgr.commit(tx)`
  ends it. `tx.mutations` is a list with one entry per row the transaction changed; each entry has `table_name`.
  The list is still filled after the commit.
- `db.execute("EXPLAIN SELECT ...")` returns one row per plan line, the text in `row[0]`; a lookup that uses an
  index shows a line starting with `IndexScan(`.

## The design in short

A materialized view is an ordinary table: a `Schema` and a `TableStore` like any other, registered under the
view's name. So `SELECT`, joins, `EXPLAIN` and `CREATE INDEX` work on it with no change to planner or executor,
and its rows and definition are in the checkpoint snapshot already. What makes it a view is one entry in
`Schema.options`:

```
schema.options["materialized_view"] = {
    "query_sql": <text of the SELECT>,
    "base_tables": <sorted list of lower-case table names in FROM and JOIN>,
    "stale": <bool>,
    "last_refreshed_ts": <float, from Database.now()>,
}
```

Call this dict the view's meta. Rows of a view are stored as versions with `created_tx = 0`, which every
transaction sees.

## Step 1: lexer, AST, parser

- `chronicledb/lexer.py`: add `MATERIALIZED`, `VIEW`, `REFRESH` to `KEYWORDS`.
- `chronicledb/ast_nodes.py`, three frozen dataclasses:
  - `CreateMatViewStmt`: `view_name: str`, `query: SelectStmt`, `query_sql: str`, `if_not_exists: bool = False`
  - `RefreshMatViewStmt`: `view_name: str`
  - `DropMatViewStmt`: `view_name: str`, `if_exists: bool = False`
- `chronicledb/parser.py`:
  - `_parse_create`: directly after `CREATE`, if the keyword `MATERIALIZED` follows: expect `VIEW`, optional
    `IF NOT EXISTS`, the name (`_expect_ident`), expect `AS`; remember the current token as `start`; parse the
    query with `self._parse_select()`; the current token is now `end` (a `;` or the end of input). The query text
    is `self.sql[offset(start):offset(end)].strip()`.
  - New helper `_token_offset(self, tok) -> int`: the index of the token's first character in `self.sql`, computed
    from `tok.line` and `tok.col`: the lengths of the lines before it, plus one newline each, plus `tok.col - 1`.
    For the end-of-input token this is `len(self.sql)`.
  - `_parse_drop`: `DROP MATERIALIZED VIEW [IF EXISTS] name` returns `DropMatViewStmt`.
  - `parse_statement`: `REFRESH MATERIALIZED VIEW name` returns `RefreshMatViewStmt`.

Tests, in the new file `tests/test_matview.py`, class `TestMatViewParser`:

- `Parser("CREATE MATERIALIZED VIEW IF NOT EXISTS v AS\n  SELECT a, b FROM t WHERE a > 1 ;  SELECT 1").parse_all()`
  gives two statements; the first is a `CreateMatViewStmt` with `view_name == "v"`, `if_not_exists` true and
  `query_sql == "SELECT a, b FROM t WHERE a > 1"`.
- `REFRESH MATERIALIZED VIEW v` and `DROP MATERIALIZED VIEW IF EXISTS v` parse to their statements.
- `CREATE MATERIALIZED VIEW v AS INSERT INTO t VALUES (1)` raises `ParseError`.

Run the tests.

## Step 2: storage and catalog

`chronicledb/storage.py`: new method
`TableStore.replace_all_rows(self, rows: Sequence[Sequence[Any]], created_ts: float) -> None`:
empty `_versions`, set `_next_row_id` back to 1, clear every index (`idx.clear()`), then for each row call
`add_version` with `RowVersion(row_id=self.allocate_row_id(), values=list(row), created_tx=0, created_ts=created_ts)`.
`add_version` fills the indexes again; index definitions stay. Values are stored as given, with no type coercion.

`chronicledb/catalog.py`, new methods of `Catalog`:

- `is_materialized_view(self, name: str) -> bool`: the table exists and its `options` has the key
  `"materialized_view"`. An unknown name gives `False`.
- `get_materialized_view_meta(self, name: str) -> Dict[str, Any]`: the meta dict itself (not a copy), so callers
  change `stale` and `last_refreshed_ts` in place. Not a view, or unknown:
  `CatalogError(f"Not a materialized view: {name!r}")`.
- `list_materialized_views(self) -> List[str]`: the view names, sorted.
- `get_materialized_view_status(self, name: str) -> Dict[str, Any]`: a new dict with `"name"` (as created),
  `"stale"`, `"base_tables"`, `"last_refreshed_ts"`, `"query_sql"` and `"row_count"`
  (`self.storage.get_table(name).row_version_count()`). Not a view: the same `CatalogError`.
- `drop_table`: after the existing foreign-key check, add: if any materialized view other than the table itself
  has this table's lower-case name in its `base_tables`, raise
  `ConstraintError(f"Cannot drop table {table_name!r}: used by materialized view {view_name!r}")`.

No new tests in this step; step 3 exercises these methods. Run the tests.

## Step 3: engine, create, refresh, drop (`chronicledb/engine.py`)

All three are handled in `execute_statement` next to the other DDL statements (before the DML part). They do not
use the caller's transaction.

- Helper `_materialize(self, query: SelectStmt) -> Tuple[List[str], List[Tuple[Any, ...]]]`: start an own
  transaction with `self.tx_mgr.begin(read_only=True, autocommit=True)`, run `self._exec_select(query, tx)`, and
  commit that transaction with `self.tx_mgr.commit(tx)` in a `finally`. Return the result's columns and rows. So a
  view always holds committed data only, also when the session has an open transaction. Nothing is logged for it.
- Helper for the column type, from the values of one column: the type of the first value that is not `None`:
  `bool` gives `BOOL` (test `bool` before `int`), `int` `INT`, `float` `FLOAT`, `str` `TEXT`, `dict` or `list`
  `JSON`; no such value gives `TEXT`.
- `CreateMatViewStmt`:
  1. If `self.catalog.has_table(view_name)`: with `IF NOT EXISTS` do nothing and return; otherwise raise
     `CatalogError(f"Table already exists: {view_name!r}")`.
  2. `base_tables`: the lower-case names of `query.from_table` and of every `query.joins[i].table`, without
     duplicates, sorted. No `FROM` gives an empty list.
  3. `cols, rows = self._materialize(stmt.query)`. An unknown table raises `CatalogError` here by itself.
  4. Build `Schema(table_name=view_name, columns=[ColumnDef(name=..., data_type=...)], options={"materialized_view": meta})`
     with `stale` false and `last_refreshed_ts = ts = self.now()`. All columns are nullable, without constraints.
     Two result columns of the same name raise `CatalogError` (the `Schema` constructor does that).
  5. `self.catalog.register_schema(schema)`, then `replace_all_rows(rows, ts)` on its store.
  6. Log `self.wal.append(0, WalRecordKind.EXT_DDL, {"op": "CREATE_MATVIEW", "schema": schema.to_dict(), "rows": [list(r) for r in rows], "ts": ts})`.
- `RefreshMatViewStmt`: get the meta (this raises `CatalogError` when it is not a view); parse the stored text
  with `Parser(meta["query_sql"]).parse_single()`; materialize; `replace_all_rows(rows, ts)` with `ts = self.now()`;
  set `stale` false and `last_refreshed_ts = ts`; log
  `{"op": "REFRESH_MATVIEW", "name": view_name, "rows": [...], "ts": ts}` as `EXT_DDL` with transaction id 0.
  Indexes on the view are refilled by `replace_all_rows`.
- `DropMatViewStmt`: if the name is not a materialized view: with `IF EXISTS` and no table of that name, do
  nothing; otherwise raise `CatalogError` (so `DROP MATERIALIZED VIEW` on a plain table is a `CatalogError`, with
  or without `IF EXISTS`). Else `self.catalog.drop_table(view_name)` and log the existing record
  `WalRecordKind.DROP_TABLE` with `{"table_name": view_name}`, as `DROP TABLE` does.
- `DropTableStmt` on a materialized view: raise
  `ExecutionError(f"{name!r} is a materialized view; use DROP MATERIALIZED VIEW")` before anything else.
- `_exec_insert`, `_exec_update`, `_exec_delete`: first line, if the target is a materialized view, raise
  `ExecutionError(f"Cannot modify materialized view {name!r}")`.
- Each of the three statements returns a `QueryResult` whose message is `CREATE MATERIALIZED VIEW <name>`,
  `REFRESH MATERIALIZED VIEW <name>` or `DROP MATERIALIZED VIEW <name>`.

Tests (class `TestMatViewEngine`, `setUp` with `Database()`, a base table and rows):

- create a view with `GROUP BY`; `SELECT ... FROM view WHERE ... ORDER BY ...` returns the stored rows; the status
  is fresh with the right `base_tables` and `row_count`;
- a view over a join lists both base tables, sorted;
- insert, update and delete on the view raise `ExecutionError`;
- a second `CREATE` raises `CatalogError`, with `IF NOT EXISTS` it does nothing; `REFRESH` of an unknown name
  raises `CatalogError`;
- `DROP TABLE` of a base table raises `ConstraintError`, `DROP TABLE` of the view raises `ExecutionError`; after
  `DROP MATERIALIZED VIEW` the base table can be dropped.

Run the tests.

## Step 4: staleness and statistics (`chronicledb/engine.py`)

- New method `_mark_views_stale(self, tx) -> None`: the changed tables are the lower-case `table_name`s in
  `tx.mutations`. For every materialized view whose `base_tables` contains one of them and whose `stale` is false:
  set `stale` true and collect the name. If any name was collected, log one record
  `self.wal.append(0, WalRecordKind.EXT_DDL, {"op": "MATVIEW_STALE", "names": [...]})`.
- Call it directly after a successful commit, in both places: at the end of `commit_transaction`, and in
  `execute_statement` after `self.tx_mgr.commit(run_tx)` of the autocommit path (`tx.mutations` is still filled
  after the commit).
- Consequences, all decided: a change that is rolled back or not yet committed does not make a view stale; an
  `UPDATE` or `DELETE` that matches no row does not either; a refresh of one view does not make a view built on
  it stale.
- `stats()`: add the key `"materialized_views"`: a dict from view name to its status dict.

Tests (class `TestMatViewEngine`):

- with `db = Database(clock=...)` and a settable clock: after a committed insert on the base table the status is
  stale and the view still returns the old rows; after `REFRESH` it is fresh, returns the new rows and
  `last_refreshed_ts` is the clock's new value;
- a change inside `tx = db.begin_transaction()` makes the view stale only after `db.commit_transaction(tx)`;
  after `db.rollback_transaction(tx)` it stays fresh; an `UPDATE` matching no row keeps it fresh;
- `db.stats()["materialized_views"]` has the view.

Run the tests.

## Step 5: restart (`chronicledb/engine.py`)

A checkpoint needs no code: the snapshot holds the view's schema with its meta and its rows.

`_replay_record`: add a branch for `WalRecordKind.EXT_DDL`, by `payload["op"]`:

- `"CREATE_MATVIEW"`: `schema = Schema.from_dict(p["schema"])`; if the catalog has no table of that name,
  `register_schema(schema)`; then `replace_all_rows(p["rows"], p["ts"])` on its store.
- `"REFRESH_MATVIEW"`: if the name is a materialized view: `replace_all_rows(p["rows"], p["ts"])`, `stale` false,
  `last_refreshed_ts = p["ts"]`.
- `"MATVIEW_STALE"`: for each name that is a materialized view, set `stale` true.
- Any other `op`: ignore.

Tests (class `TestMatViewRestart`, with `tempfile.TemporaryDirectory()` and `Database(data_dir=tmp)`):

- create a view, change the base table, `close()`; a new `Database(data_dir=tmp)` has the view with its old rows
  and `stale` true; `REFRESH` there, `close()`, open again: fresh, with the new rows;
- the same with a `db.checkpoint()` before the first `close()`.

Run the tests.

## Decided behaviour, in one table

| Case | Result |
| --- | --- |
| `CREATE` when a table or view of that name exists | `CatalogError`; with `IF NOT EXISTS` nothing happens |
| `REFRESH` or status of something that is not a view | `CatalogError` |
| `DROP MATERIALIZED VIEW` of a missing name | `CatalogError`; with `IF EXISTS` nothing happens |
| `DROP MATERIALIZED VIEW` of a plain table | `CatalogError` |
| `DROP MATERIALIZED VIEW` of a view that another view reads | `ConstraintError` (from `Catalog.drop_table`) |
| `INSERT`, `UPDATE`, `DELETE` on a view | `ExecutionError` |
| `DROP TABLE` of a view | `ExecutionError` |
| `DROP TABLE` of a table a view reads | `ConstraintError` |
| Committed row change on a base table | view `stale` true until the next `REFRESH` |
| Rolled-back, uncommitted or zero-row change | view stays fresh |
| Reading a stale view | returns the stored rows, no error, no automatic refresh |

## Definition of done

- `python3 -m unittest discover -s tests -v` passes: the 21 old tests and your new ones.
- Only the six source files and `tests/test_matview.py` are changed.
- Final message: the files you changed and the last lines of the test output.
