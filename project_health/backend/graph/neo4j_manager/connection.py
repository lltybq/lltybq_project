from typing import Optional, Dict, Any, List
from contextlib import contextmanager
import logging
from py2neo import Graph, Node, Relationship, Subgraph
from py2neo.errors import ConnectionUnavailable, AuthError, Neo4jError
from config import Neo4jConfig, DEFAULT_CONFIG, get_config


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Neo4jConnection:
    def __init__(self, config: Optional[Neo4jConfig] = None):
        self.config = config if config else DEFAULT_CONFIG
        self._graph: Optional[Graph] = None
        self._connected: bool = False
    
    def connect(self) -> bool:
        try:
            self.config.validate()
            
            logger.info(f"正在连接 Neo4j 数据库: {self.config.uri}")
            
            self._graph = Graph(
                self.config.uri,
                auth=(self.config.username, self.config.password),
                name=self.config.database if self.config.database else "neo4j",
                max_connection_pool_size=self.config.max_connection_pool_size
            )
            
            self._graph.run("RETURN 1").evaluate()
            
            self._connected = True
            logger.info(f"成功连接到 Neo4j 数据库: {self.config.uri}")
            return True
            
        except ConnectionUnavailable as e:
            logger.error(f"无法连接到 Neo4j 数据库: {e}")
            self._connected = False
            raise
        except AuthError as e:
            logger.error(f"Neo4j 认证失败: {e}")
            self._connected = False
            raise
        except Exception as e:
            logger.error(f"连接 Neo4j 时发生错误: {e}")
            self._connected = False
            raise
    
    def disconnect(self):
        if self._graph:
            self._graph = None
            self._connected = False
            logger.info("已断开 Neo4j 数据库连接")
    
    @property
    def is_connected(self) -> bool:
        return self._connected and self._graph is not None
    
    @property
    def graph(self) -> Graph:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库，请先调用 connect() 方法")
        return self._graph
    
    @contextmanager
    def transaction(self):
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        tx = self._graph.begin()
        try:
            yield tx
            tx.commit()
        except Exception as e:
            tx.rollback()
            logger.error(f"事务执行失败，已回滚: {e}")
            raise
    
    def run_query(self, query: str, parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            result = self._graph.run(query, parameters or {})
            return [dict(record) for record in result]
        except Neo4jError as e:
            logger.error(f"执行查询失败: {e}")
            raise
    
    def run_query_single(self, query: str, parameters: Dict[str, Any] = None) -> Optional[Dict[str, Any]]:
        results = self.run_query(query, parameters)
        return results[0] if results else None
    
    def create_index(self, label: str, property_key: str) -> bool:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            query = f"CREATE INDEX IF NOT EXISTS FOR (n:{label}) ON (n.{property_key})"
            self._graph.run(query)
            logger.info(f"已为标签 {label} 的属性 {property_key} 创建索引")
            return True
        except Exception as e:
            logger.error(f"创建索引失败: {e}")
            return False
    
    def create_unique_constraint(self, label: str, property_key: str) -> bool:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            query = f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{property_key} IS UNIQUE"
            self._graph.run(query)
            logger.info(f"已为标签 {label} 的属性 {property_key} 创建唯一约束")
            return True
        except Exception as e:
            logger.error(f"创建唯一约束失败: {e}")
            return False
    
    def drop_index(self, label: str, property_key: str) -> bool:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            query = f"DROP INDEX IF EXISTS idx_{label}_{property_key}"
            self._graph.run(query)
            logger.info(f"已删除标签 {label} 的属性 {property_key} 的索引")
            return True
        except Exception as e:
            logger.error(f"删除索引失败: {e}")
            return False
    
    def get_database_info(self) -> Dict[str, Any]:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            node_count = self._graph.run("MATCH (n) RETURN COUNT(n) AS count").evaluate()
            relationship_count = self._graph.run("MATCH ()-[r]->() RETURN COUNT(r) AS count").evaluate()
            label_count = self._graph.run("CALL db.labels() YIELD label RETURN COUNT(label) AS count").evaluate()
            
            return {
                "uri": self.config.uri,
                "database": self.config.database,
                "node_count": node_count,
                "relationship_count": relationship_count,
                "label_count": label_count,
                "is_connected": self.is_connected
            }
        except Exception as e:
            logger.error(f"获取数据库信息失败: {e}")
            return {"error": str(e)}
    
    def clear_database(self) -> bool:
        if not self.is_connected:
            raise ConnectionError("未连接到 Neo4j 数据库")
        
        try:
            logger.warning("正在清空数据库...")
            self._graph.run("MATCH (n) DETACH DELETE n")
            logger.info("数据库已清空")
            return True
        except Exception as e:
            logger.error(f"清空数据库失败: {e}")
            return False
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()
        return False


def test_connection(config: Optional[Neo4jConfig] = None) -> bool:
    try:
        with Neo4jConnection(config) as conn:
            info = conn.get_database_info()
            print(f"连接成功!")
            print(f"URI: {info['uri']}")
            print(f"数据库: {info['database']}")
            print(f"节点数: {info['node_count']}")
            print(f"关系数: {info['relationship_count']}")
            print(f"标签数: {info['label_count']}")
            return True
    except Exception as e:
        print(f"连接失败: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("Neo4j 连接测试")
    print("=" * 60)
    
    test_connection()
