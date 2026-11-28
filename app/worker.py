import asyncio
import imaplib
import logging
from collections.abc import Callable

from sqlalchemy.exc import OperationalError

from app.config import get_settings
from app.db import make_engine
from app.embedding import E5
from app.expert import MailWorker
from app.indexing import Indexer

log = logging.getLogger(__name__)


async def run_periodically(
    operation: Callable[[], bool | int], interval: float, *, drain: bool = False
) -> None:
    while True:
        try:
            did_work = await asyncio.to_thread(operation)
        except (OperationalError, imaplib.IMAP4.error, OSError) as error:
            log.warning("%s failed (%s)", operation.__name__, type(error).__name__)
            did_work = False
        await asyncio.sleep(0 if drain and did_work else interval)


async def serve() -> None:
    settings = get_settings()
    engine = await asyncio.to_thread(make_engine, settings.database)
    indexer = Indexer(engine, settings, E5(settings))
    mail = MailWorker(engine, settings)
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(
                run_periodically(indexer.run_one, settings.worker_interval, drain=True)
            )
            if settings.smtp_ready:
                tasks.create_task(
                    run_periodically(mail.send_one, settings.worker_interval, drain=True)
                )
            if settings.imap_ready:
                tasks.create_task(run_periodically(mail.poll, settings.mail_interval))
    finally:
        await asyncio.to_thread(engine.dispose)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
