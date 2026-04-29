from contextlib import contextmanager
from typing import Generator
from sqlalchemy.orm import Session
from database.models import SessionLocal, engine, init_db, Base


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def create_tables():
    Base.metadata.create_all(bind=engine)


def drop_tables():
    Base.metadata.drop_all(bind=engine)


def reset_database():
    drop_tables()
    create_tables()
    print("数据库已重置")
