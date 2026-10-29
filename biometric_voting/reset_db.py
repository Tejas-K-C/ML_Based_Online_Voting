#!/usr/bin/env python3
"""Drop every table in the configured database and recreate the schema."""

from database.db import get_connection, init_db


def reset_database() -> None:
    """Drops all tables (with foreign-key checks disabled) and re-initialises."""
    connection = get_connection()
    cursor = connection.cursor()

    try:
        # Disable foreign-key checks to avoid 3730 / 1217 constraint errors.
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        cursor.execute("SHOW TABLES")
        tables = [row[0] for row in cursor.fetchall()]

        for table in tables:
            cursor.execute(f"DROP TABLE IF EXISTS `{table}`")
            print(f"[DB] Dropped table: {table}")

        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        connection.commit()
        print("[DB] All tables dropped successfully.")
    except Exception as error:
        print(f"[DB] Error dropping tables: {error}")
        connection.rollback()
        raise
    finally:
        cursor.close()
        connection.close()

    init_db()
    print("[DB] Database reset complete - all tables recreated fresh.")


if __name__ == "__main__":
    reset_database()
