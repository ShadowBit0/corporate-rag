"""Initialize the local knowledge store."""

from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = Path(__file__).with_name("0001_schema.sql").read_text(encoding="utf-8")
    for statement in schema.split(";"):
        if statement.strip():
            op.execute(statement)
    op.execute("INSERT INTO index_revision (id, revision) VALUES (1, 0)")
    op.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5("
        "chunk_id UNINDEXED, original, normalized, tokenize='unicode61')"
    )


def downgrade() -> None:
    raise NotImplementedError("Restore a database backup to roll back the initial schema")
