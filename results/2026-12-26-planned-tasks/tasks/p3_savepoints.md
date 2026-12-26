# PLAN p3: transaction savepoints

## Goal

Add nested savepoints to ChronicleDB transactions: `SAVEPOINT name`, `ROLLBACK TO [SAVEPOINT] name` and
`RELEASE [SAVEPOINT] name`, in SQL and as `Database` methods. A partial rollback undoes the row changes made since
the savepoint, in memory and after a restart from the write-ahead log.

This plan is complete. Every design decision is made: follow it step by step, do not redesign,
do not add features it does not name. Where it names a function, a field or an error type, use exactly that.

## Rules

- Python 3.10 compatible, standard library only.
- Change only: `chronicledb/lexer.py`, `chronicledb/ast_nodes.py`, `chronicledb/parser.py`, `chronicledb/wal.py`,
  `chronicledb/storage.py`, `chronicledb/mvcc.py`, `chronicledb/engine.py`, and the new file
  `tests/test_savepoints.py`.
- After every step run `python3 -m unittest discover -s tests` from the repository root. All tests must pass before
  you go on.
- Known defect of the code base, not part of this task: a `SELECT` with an aggregate but without `GROUP BY`
  (for example `SELECT COUNT(*) FROM t`) crashes. Do not fix it; in your tests check rows with
  `SELECT ... ORDER BY ...` instead.

## What to read

Read only this:

- `chronicledb/lexer.py`: the `KEYWORDS` set.
- `chronicledb/ast_nodes.py`: `BeginStmt`, `CommitStmt`, `RollbackStmt`.
- `chronicledb/parser.py`: the helper methods at the top of `Parser`, `parse_statement`.
- `chronicledb/wal.py`: `WalRecordKind`, `WalRecord`, `WriteAheadLog.append`, `collect_committed_records`.
- `chronicledb/storage.py`: `RowVersion`, and in `TableStore`: `add_version`, `get_chain`, `undo_tx_mutations`,
  `rebuild_indexes`.
- `chronicledb/mvcc.py`: all of it (180 lines).
- `chronicledb/engine.py`: `_recover`, `begin_transaction`, `commit_transaction`, `rollback_transaction`,
  `execute_statement`, and how `_exec_insert`, `_exec_update` and `_exec_delete` append a `TxMutation` and a WAL
  record for every row they change.
- `tests/test_storage_mvcc.py` and `tests/test_engine_e2e.py` (the restart test) for the test style.

Do not read: `planner.py`, `executor.py`, `catalog.py`, `functions.py`, `stats.py`, `migration.py`, `cli.py`,
`types.py` (you need only `TransactionError(message)` and `ParseError` from `chronicledb.types`).

Facts you need about the existing code:

- A row is a chain (list) of `RowVersion`s in `TableStore._versions[row_id]`, oldest first.
  An `INSERT` appends a version with `created_tx = tx_id`. An `UPDATE` sets `deleted_tx = tx_id` on the last
  version and appends a new one. A `DELETE` sets `deleted_tx = tx_id` on the last version.
- Each change appends one `TxMutation` to `tx.mutations` (`op` is `"INSERT"`, `"UPDATE"` or `"DELETE"`;
  `prev_deleted_tx` is the old `deleted_tx` of the version that was marked) and one WAL record of kind
  `INSERT`, `UPDATE` or `DELETE` with the transaction's id.
- A transaction holds a write lock on every row it changed (`TransactionManager._row_write_locks`,
  `tx.write_set`), so nobody else adds versions to those chains while it is active.
- For the storage test in step 2, a table store is built like this:
  `TableStore(Schema(table_name="t", columns=[ColumnDef(name="v", data_type=DataType.INT)]))`, with `Schema`,
  `ColumnDef` and `DataType` imported from `chronicledb.types`; a version is
  `RowVersion(row_id=1, values=[10], created_tx=0)`.

## Step 1: lexer, AST, parser

- `chronicledb/lexer.py`: add `SAVEPOINT`, `RELEASE`, `TO` to `KEYWORDS`.
- `chronicledb/ast_nodes.py`: three frozen dataclasses, each with one field `name: str`:
  `SavepointStmt`, `ReleaseSavepointStmt`, `RollbackToSavepointStmt`.
- `chronicledb/parser.py`, in `parse_statement`:
  - `SAVEPOINT <name>` returns `SavepointStmt`.
  - `RELEASE [SAVEPOINT] <name>` returns `ReleaseSavepointStmt`.
  - `ROLLBACK [TRANSACTION]`: if the keyword `TO` follows, read an optional `SAVEPOINT` and the name and return
    `RollbackToSavepointStmt`; otherwise return `RollbackStmt()` as today.
  - Names are read with `_expect_ident()`; a missing name is the `ParseError` that helper raises.

Tests, in the new file `tests/test_savepoints.py`, class `TestSavepointParser`: each of `SAVEPOINT a`, `RELEASE a`,
`RELEASE SAVEPOINT a`, `ROLLBACK TO a`, `ROLLBACK TRANSACTION TO SAVEPOINT a` parses to the right statement with
`name == "a"`; `ROLLBACK` still gives `RollbackStmt`; `SAVEPOINT` alone raises `ParseError`.

Run the tests.

## Step 2: undo one change (`chronicledb/storage.py`)

New method `TableStore.undo_mutation(self, op: str, row_id: int, tx_id: int, prev_deleted_tx: Optional[int]) -> None`.
It reverses the newest change that transaction `tx_id` made to one row:

1. Take the chain of `row_id`. If there is none, return.
2. If `op` is `"INSERT"` or `"UPDATE"` and the last version has `created_tx == tx_id`: remove that version.
3. If `op` is `"UPDATE"` or `"DELETE"` and the chain is not empty and its last version has `deleted_tx == tx_id`:
   set that version's `deleted_tx` to `prev_deleted_tx`.
4. If the chain is now empty, delete the row id from `_versions`.

It does not touch the indexes; the caller rebuilds them once per table.

Test (class `TestSavepointStorage`): build a `TableStore` for a one-column schema, add a version of transaction 0,
mark it deleted by transaction 5 and add a second version of transaction 5 (an update); after
`undo_mutation("UPDATE", row_id, 5, None)` the chain has one version with `deleted_tx is None`.

Run the tests.

## Step 3: savepoints in the transaction manager (`chronicledb/mvcc.py`)

- New dataclass `Savepoint`: `name: str`, `mutation_count: int` (the length of `tx.mutations` when it was made).
- `Transaction` gets `savepoints: List[Savepoint] = field(default_factory=list)`: a stack, newest last.
- Names are compared in lower case. Duplicate names are allowed; a name always means the newest savepoint of that
  name (search the stack from the end).
- Three new methods of `TransactionManager`. Each first checks `tx.status == TxStatus.ACTIVE` and raises
  `TransactionError` otherwise. An unknown name raises `TransactionError(f"Unknown savepoint: {name!r}")`.
  - `create_savepoint(self, tx, name) -> None`: push `Savepoint(name, len(tx.mutations))`.
  - `release_savepoint(self, tx, name) -> None`: find the savepoint; remove it and all savepoints after it. The
    changes stay.
  - `rollback_to_savepoint(self, tx, name, storage) -> None`:
    1. Find the savepoint at stack index `i`.
    2. Take the mutations from `mutation_count` to the end and walk them newest first. For each call
       `storage.get_table(m.table_name).undo_mutation(m.op, m.row_id, tx.tx_id, m.prev_deleted_tx)`.
    3. Call `rebuild_indexes()` once on every table touched in step 2.
    4. Cut `tx.mutations` back to `mutation_count`.
    5. Remove the savepoints after index `i`. The savepoint itself stays, so the transaction can roll back to it
       again.
    6. Locks: the keys still needed are `(m.table_name.lower(), m.row_id)` of the remaining mutations. Every other
       key in `tx.write_set` is removed from `tx.write_set`, and from `_row_write_locks` if this transaction owns
       it. So a row first changed after the savepoint becomes free for other transactions; a row also changed
       before it stays locked.
- Savepoints are allowed in a read-only transaction (they then do nothing). Commit and full rollback need no
  change: the savepoints go away with the transaction.

Tests (class `TestSavepointManager`, through `Database()` with `tx = db.begin_transaction()` and
`db.execute(sql, tx=tx)`, calling the manager as `db.tx_mgr.create_savepoint(tx, "a")` and so on):

- insert, update and delete after a savepoint, roll back to it: `SELECT ... ORDER BY id` with `tx=tx` shows the
  state at the savepoint; a second change and a second rollback to the same name work too;
- an unknown name raises `TransactionError`; rollback to an outer savepoint removes the inner one.

Run the tests.

## Step 4: write-ahead log (`chronicledb/wal.py`)

- `WalRecordKind` gets `SAVEPOINT = 14`, `ROLLBACK_TO_SAVEPOINT = 15`, `RELEASE_SAVEPOINT = 16`. The payload of
  all three is `{"name": <name>}`.
- `collect_committed_records(records)` must drop what a partial rollback undid. Replay itself
  (`Database._replay_record`) stays unchanged, because it never sees those records. Algorithm:
  1. First pass over the records in order, with per transaction id: a list `data` of the LSNs of its row records
     (kinds `INSERT`, `UPDATE`, `DELETE`, `EXT_DML`) and a stack of `(lower-case name, len(data) at that moment)`.
     - `SAVEPOINT`: push.
     - `RELEASE_SAVEPOINT`: find the newest entry of that name; remove it and the entries after it.
     - `ROLLBACK_TO_SAVEPOINT`: find the newest entry of that name; add the LSNs in `data` from its position to
       the end to a set `dropped`; cut `data` back to that position; remove the stack entries after it (it stays).
     - A marker whose name is not on the stack is ignored.
     - Records with `tx_id == 0` take no part in this.
  2. Second pass: the existing filter, which in addition skips the three new kinds and every record whose `lsn` is
     in `dropped`.

Test (class `TestSavepointWal`, with an in-memory `WriteAheadLog()` as in `tests/test_wal.py`): transaction 1 logs
`BEGIN`, `INSERT` row 1, `SAVEPOINT a`, `INSERT` row 2, `SAVEPOINT b`, `INSERT` row 3, `ROLLBACK_TO_SAVEPOINT a`,
`INSERT` row 4, `COMMIT`. `collect_committed_records` returns exactly the inserts of rows 1 and 4.

Run the tests.

## Step 5: engine (`chronicledb/engine.py`)

- Three new public methods of `Database`, each `(self, name: str, tx: Optional[Transaction] = None) -> None`:
  `savepoint`, `release_savepoint`, `rollback_to_savepoint`.
  1. The transaction is `tx` if given, else `self._current_tx` (the one opened by SQL `BEGIN`). If there is none,
     raise `TransactionError("SAVEPOINT requires an active transaction")` (with the statement's own word).
  2. Call the transaction manager method first, so that an unknown name raises before anything is logged
     (`rollback_to_savepoint` passes `self.storage`).
  3. Then append the WAL record: `self.wal.append(tx.tx_id, WalRecordKind.<kind>, {"name": name})`.
- `execute_statement`: handle the three statements next to `RollbackStmt` (before the DML part, which would wrap
  them in an autocommit transaction). Each calls its method with the `tx` argument and returns a `QueryResult`
  with the message `SAVEPOINT <name>`, `RELEASE <name>` or `ROLLBACK TO <name>`.
- Outside a transaction (no `tx`, no `BEGIN`) all three raise `TransactionError`.
- `_recover` and `_replay_record` are not changed.

Tests (class `TestSavepointEngine`):

- SQL in session mode: `BEGIN`, insert, `SAVEPOINT a`, insert, `ROLLBACK TO a`, `COMMIT`; only the first row is
  there. The same with the `tx=` form and with the long spellings.
- `SAVEPOINT a` without a transaction raises `TransactionError`.
- Duplicate names: `SAVEPOINT a`, insert 1, `SAVEPOINT a`, insert 2, `ROLLBACK TO a` removes row 2 only;
  `RELEASE a` then `ROLLBACK TO a` removes row 1.
- `RELEASE` keeps the rows; `ROLLBACK TO` a released name raises `TransactionError`.
- Locks: `tx1` updates row 1 after a savepoint and rolls back to it; then `tx2` can update row 1. A row that `tx1`
  updated before the savepoint still raises `TransactionError` for `tx2`.
- Unique values: a row with a `UNIQUE` value inserted after the savepoint and rolled back can be inserted again.
- Restart: with `Database(data_dir=tmp)`, in one transaction insert row 1, savepoint, insert row 2 and update
  row 1, roll back to the savepoint, insert row 3, commit, `close()`. A new `Database(data_dir=tmp)` shows row 1
  with its first value and row 3, and no row 2.

Run the tests.

## Decided behaviour, in one table

| Case | Result |
| --- | --- |
| Any of the three statements without an active transaction | `TransactionError` |
| Unknown savepoint name | `TransactionError`; nothing is logged or changed |
| Same name twice | allowed; the newest one is meant |
| `ROLLBACK TO a` | undoes the changes after `a`, removes later savepoints, keeps `a` |
| `RELEASE a` | removes `a` and later savepoints, keeps all changes |
| Names | case-insensitive |
| Plain `ROLLBACK`, `COMMIT` | as before; all savepoints end with the transaction |
| Row locks after `ROLLBACK TO a` | released for rows changed only after `a` |
| Restart after commit | changes undone by `ROLLBACK TO` do not come back |

## Definition of done

- `python3 -m unittest discover -s tests -v` passes: the 21 old tests and your new ones.
- Only the seven source files and `tests/test_savepoints.py` are changed.
- Final message: the files you changed and the last lines of the test output.
