
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime

from config import BASE_DIR

DATABASE_PATH = BASE_DIR / "inspection_history.db"
IMAGE_DIR = BASE_DIR / "inspection_images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def get_connection():
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_date TEXT NOT NULL,
                image_name TEXT,
                model TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL,
                image_path TEXT
            )
        """)

        # Migrate existing databases without losing records
        columns = {
            row[1] for row in connection.execute(
                "PRAGMA table_info(inspections)"
            )
        }

        if "image_path" not in columns:
            connection.execute(
                "ALTER TABLE inspections ADD COLUMN image_path TEXT"
            )


def save_inspection(
    image_name,
    image_bytes,
    model,
    prediction,
    confidence
):

    # Generate a unique filename to avoid overwriting images
    extension = Path(image_name).suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        extension = ".png"

    unique_name = f"{uuid.uuid4().hex}{extension}"
    image_path = IMAGE_DIR / unique_name

    # Save original uploaded image
    image_path.write_bytes(image_bytes)

    inspection_date = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    try:
        with get_connection() as connection:

            connection.execute("""
                INSERT INTO inspections (
                    inspection_date,
                    image_name,
                    model,
                    prediction,
                    confidence,
                    image_path
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                inspection_date,
                image_name,
                model,
                prediction,
                float(confidence),
                str(image_path)
            ))

    except Exception:
        # Avoid leaving an unreferenced image if saving fails
        image_path.unlink(missing_ok=True)
        raise


def get_inspections():

    with get_connection() as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM inspections
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def clear_inspections():

    with get_connection() as connection:

        rows = connection.execute(
            "SELECT image_path FROM inspections"
        ).fetchall()

        connection.execute("DELETE FROM inspections")

    for (image_path,) in rows:
        if image_path:
            path = Path(image_path)

            # Only delete files inside our image archive
            if path.parent.resolve() == IMAGE_DIR.resolve():
                path.unlink(missing_ok=True)


def delete_inspection(inspection_id):

    with get_connection() as connection:

        row = connection.execute(
            "SELECT image_path FROM inspections WHERE id = ?",
            (inspection_id,)
        ).fetchone()

        if row is None:
            return False

        image_path = row[0]

        connection.execute(
            "DELETE FROM inspections WHERE id = ?",
            (inspection_id,)
        )

    # Delete the associated image safely
    if image_path:
        path = Path(image_path)

        if path.parent.resolve() == IMAGE_DIR.resolve():
            path.unlink(missing_ok=True)

    return True

initialize_database()
