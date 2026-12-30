"""Create a safe online SQLite backup using Python's built-in sqlite3 backup API.

Usage:
    python scripts/backup_sqlite.py
    python scripts/backup_sqlite.py --db data/quizloop.db --out-dir data/backups
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


def backup_database(db_path: Path, out_dir: Path) -> Path:
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = out_dir / f"quizloop_{stamp}.db"
    with sqlite3.connect(db_path) as src, sqlite3.connect(dest) as dst:
        src.backup(dst)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Back up QuizLoop SQLite database")
    parser.add_argument("--db", type=Path, default=Path("data/quizloop.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/backups"))
    args = parser.parse_args()
    dest = backup_database(args.db, args.out_dir)
    print(f"Backup written to {dest}")


if __name__ == "__main__":
    main()
