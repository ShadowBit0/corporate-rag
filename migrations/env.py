from alembic import context

from app.config import get_settings
from app.db import make_engine, metadata

engine = context.config.attributes.get("engine") or make_engine(get_settings().database)

with engine.connect().execution_options(write=True) as connection:
    context.configure(connection=connection, target_metadata=metadata, transactional_ddl=True)
    with context.begin_transaction():
        context.run_migrations()
