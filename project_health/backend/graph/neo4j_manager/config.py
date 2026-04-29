import os
from dataclasses import dataclass
from typing import Optional
from pathlib import Path


@dataclass
class Neo4jConfig:
    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str = "password"
    database: str = "neo4j"
    max_connection_pool_size: int = 50
    connection_timeout: int = 30
    max_retry_time: int = 30
    
    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "password"),
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
            max_connection_pool_size=int(os.getenv("NEO4J_MAX_POOL_SIZE", "50")),
            connection_timeout=int(os.getenv("NEO4J_CONNECTION_TIMEOUT", "30")),
            max_retry_time=int(os.getenv("NEO4J_MAX_RETRY_TIME", "30"))
        )
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "Neo4jConfig":
        return cls(
            uri=config_dict.get("uri", "bolt://localhost:7687"),
            username=config_dict.get("username", "neo4j"),
            password=config_dict.get("password", "password"),
            database=config_dict.get("database", "neo4j"),
            max_connection_pool_size=config_dict.get("max_connection_pool_size", 50),
            connection_timeout=config_dict.get("connection_timeout", 30),
            max_retry_time=config_dict.get("max_retry_time", 30)
        )
    
    def to_dict(self) -> dict:
        return {
            "uri": self.uri,
            "username": self.username,
            "password": "******",
            "database": self.database,
            "max_connection_pool_size": self.max_connection_pool_size,
            "connection_timeout": self.connection_timeout,
            "max_retry_time": self.max_retry_time
        }
    
    def validate(self) -> bool:
        if not self.uri:
            raise ValueError("Neo4j URI 不能为空")
        if not self.username:
            raise ValueError("Neo4j 用户名不能为空")
        if not self.password:
            raise ValueError("Neo4j 密码不能为空")
        return True


DEFAULT_CONFIG = Neo4jConfig()


def get_config(config_path: Optional[str] = None) -> Neo4jConfig:
    if config_path and os.path.exists(config_path):
        import json
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        return Neo4jConfig.from_dict(config_data)
    
    return Neo4jConfig.from_env()
