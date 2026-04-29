import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

Base = declarative_base()

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chat_logs.db")
DB_DIR = os.path.dirname(DB_PATH)
os.makedirs(DB_DIR, exist_ok=True)

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class ChatLog(Base):
    __tablename__ = "chat_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_input = Column(Text, nullable=False, comment="用户输入内容")
    system_response = Column(Text, nullable=False, comment="系统响应内容")
    entities_extracted = Column(Text, nullable=True, comment="提取到的实体(JSON格式)")
    knowledge_graph_result = Column(Text, nullable=True, comment="知识图谱查询结果(JSON格式)")
    processing_time_ms = Column(Float, nullable=True, comment="处理时间(毫秒)")
    session_id = Column(String(64), nullable=True, index=True, comment="会话ID")
    user_ip = Column(String(64), nullable=True, comment="用户IP地址")
    created_at = Column(DateTime, default=datetime.utcnow, index=True, comment="创建时间")
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, comment="更新时间")

    __table_args__ = (
        Index('idx_chat_logs_created_at', 'created_at'),
        Index('idx_chat_logs_session_id', 'session_id'),
    )

    def to_dict(self):
        return {
            "id": self.id,
            "user_input": self.user_input,
            "system_response": self.system_response,
            "entities_extracted": self.entities_extracted,
            "knowledge_graph_result": self.knowledge_graph_result,
            "processing_time_ms": self.processing_time_ms,
            "session_id": self.session_id,
            "user_ip": self.user_ip,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class UserSession(Base):
    __tablename__ = "user_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True, nullable=False, comment="会话ID")
    user_id = Column(String(64), nullable=True, comment="用户ID")
    start_time = Column(DateTime, default=datetime.utcnow, comment="会话开始时间")
    end_time = Column(DateTime, nullable=True, comment="会话结束时间")
    message_count = Column(Integer, default=0, comment="消息数量")
    created_at = Column(DateTime, default=datetime.utcnow, comment="创建时间")

    def to_dict(self):
        return {
            "id": self.id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "message_count": self.message_count,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db():
    Base.metadata.create_all(bind=engine)
    print(f"数据库初始化完成: {DB_PATH}")


if __name__ == "__main__":
    init_db()
