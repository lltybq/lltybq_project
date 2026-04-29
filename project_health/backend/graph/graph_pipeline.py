import os
import sys
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'nlp'))
sys.path.insert(0, os.path.dirname(__file__))

from neo4j_manager.config import Neo4jConfig, get_config, DEFAULT_CONFIG
from neo4j_manager.connection import Neo4jConnection, test_connection
from neo4j_manager.graph_builder import (
    GraphBuilder, ImportStatistics, load_sample_triples
)
from ac_matcher.aho_corasick import (
    ACMatcher, MatchResult, get_default_medical_entities
)
from entity_relation.entity_relation_definition import (
    Entity, Triple, EntityType, RelationType,
    get_all_entity_types, get_all_relation_types
)


@dataclass
class GraphPipelineResult:
    success: bool
    message: str
    import_statistics: Optional[ImportStatistics] = None
    graph_statistics: Optional[Dict[str, Any]] = None
    match_results: Optional[List[Dict[str, Any]]] = None
    errors: List[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class GraphPipeline:
    def __init__(self, config: Optional[Neo4jConfig] = None):
        self.config = config if config else DEFAULT_CONFIG
        self.connection: Optional[Neo4jConnection] = None
        self.graph_builder: Optional[GraphBuilder] = None
        self.ac_matcher: Optional[ACMatcher] = None
        self._initialized = False
    
    def initialize(self) -> bool:
        try:
            logger.info("初始化图谱管道...")
            
            logger.info("初始化 Neo4j 连接...")
            self.connection = Neo4jConnection(self.config)
            self.connection.connect()
            
            self.graph_builder = GraphBuilder(self.connection)
            
            logger.info("初始化 Aho-Corasick 匹配器...")
            self.ac_matcher = ACMatcher()
            
            self._initialized = True
            logger.info("图谱管道初始化完成")
            return True
            
        except Exception as e:
            logger.error(f"初始化失败: {e}")
            return False
    
    def connect(self) -> bool:
        if not self.connection:
            self.connection = Neo4jConnection(self.config)
        
        try:
            return self.connection.connect()
        except Exception as e:
            logger.error(f"连接失败: {e}")
            return False
    
    def disconnect(self):
        if self.connection and self.connection.is_connected:
            self.connection.disconnect()
            logger.info("已断开数据库连接")
    
    def create_indexes(self) -> bool:
        if not self.graph_builder:
            raise RuntimeError("GraphBuilder 未初始化")
        
        return self.graph_builder.create_indexes()
    
    def import_from_triples(self, triples: List[Triple], 
                            create_indexes: bool = True) -> GraphPipelineResult:
        if not self._initialized:
            if not self.initialize():
                return GraphPipelineResult(
                    success=False,
                    message="初始化失败",
                    errors=["无法初始化图谱管道"]
                )
        
        try:
            logger.info(f"开始导入 {len(triples)} 个三元组...")
            
            if create_indexes:
                logger.info("创建索引...")
                self.create_indexes()
            
            stats = self.graph_builder.import_from_triples(triples)
            
            graph_stats = self.get_graph_statistics()
            
            return GraphPipelineResult(
                success=True,
                message="导入完成",
                import_statistics=stats,
                graph_statistics=graph_stats
            )
            
        except Exception as e:
            error_msg = f"导入失败: {str(e)}"
            logger.error(error_msg)
            return GraphPipelineResult(
                success=False,
                message=error_msg,
                errors=[error_msg]
            )
    
    def import_from_json(self, json_path: str, 
                        create_indexes: bool = True) -> GraphPipelineResult:
        if not os.path.exists(json_path):
            return GraphPipelineResult(
                success=False,
                message=f"文件不存在: {json_path}",
                errors=[f"文件不存在: {json_path}"]
            )
        
        if not self._initialized:
            if not self.initialize():
                return GraphPipelineResult(
                    success=False,
                    message="初始化失败",
                    errors=["无法初始化图谱管道"]
                )
        
        try:
            logger.info(f"从 JSON 文件导入: {json_path}")
            
            if create_indexes:
                logger.info("创建索引...")
                self.create_indexes()
            
            stats = self.graph_builder.import_from_json(json_path)
            
            graph_stats = self.get_graph_statistics()
            
            return GraphPipelineResult(
                success=True,
                message="导入完成",
                import_statistics=stats,
                graph_statistics=graph_stats
            )
            
        except Exception as e:
            error_msg = f"导入失败: {str(e)}"
            logger.error(error_msg)
            return GraphPipelineResult(
                success=False,
                message=error_msg,
                errors=[error_msg]
            )
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        if not self.graph_builder:
            raise RuntimeError("GraphBuilder 未初始化")
        
        return self.graph_builder.get_graph_statistics()
    
    def clear_graph(self) -> bool:
        if not self.graph_builder:
            raise RuntimeError("GraphBuilder 未初始化")
        
        logger.warning("正在清空知识图谱...")
        return self.graph_builder.clear_graph()
    
    def match_entities(self, text: str) -> List[MatchResult]:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return self.ac_matcher.search(text)
    
    def match_entities_with_details(self, text: str) -> Dict[str, Any]:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return self.ac_matcher.search_with_details(text)
    
    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return self.ac_matcher.extract_entities(text)
    
    def add_custom_entities(self, entities: Dict[str, List[str]]):
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        self.ac_matcher.add_entities_from_dict(entities)
        self.ac_matcher.build()
        logger.info(f"已添加自定义实体，当前实体总数: {self.ac_matcher.size()}")
    
    def get_entity_types(self) -> List[str]:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return list(self.ac_matcher.get_entity_types())
    
    def get_entities_by_type(self, entity_type: str) -> List[str]:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return self.ac_matcher.get_entities_by_type(entity_type)
    
    def get_entity_count(self) -> int:
        if not self.ac_matcher:
            raise RuntimeError("ACMatcher 未初始化")
        
        return self.ac_matcher.size()
    
    def query_graph(self, query: str, 
                   parameters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        if not self.connection or not self.connection.is_connected:
            raise RuntimeError("未连接到数据库")
        
        return self.connection.run_query(query, parameters)
    
    def query_single(self, query: str, 
                    parameters: Dict[str, Any] = None) -> Optional[Dict[str, Any]]:
        if not self.connection or not self.connection.is_connected:
            raise RuntimeError("未连接到数据库")
        
        return self.connection.run_query_single(query, parameters)
    
    def close(self):
        self.disconnect()
        self._initialized = False
    
    def __enter__(self):
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def run_demo():
    print("=" * 70)
    print("知识图谱管道演示")
    print("=" * 70)
    
    config = Neo4jConfig(
        uri="bolt://localhost:7687",
        username="neo4j",
        password="password"
    )
    
    print("\n" + "=" * 70)
    print("第一部分: Aho-Corasick 多模式匹配演示")
    print("=" * 70)
    
    matcher = ACMatcher()
    
    print(f"\n已加载 {matcher.size()} 个医疗实体")
    print(f"实体类型: {', '.join(matcher.get_entity_types())}")
    
    test_texts = [
        "我最近头痛而且失眠怎么办",
        "患者出现发热、咳嗽、咳痰等症状，可能是感冒",
        "高血压患者需要长期服用硝苯地平，定期监测血压",
        "糖尿病患者应注意控制血糖，按时注射胰岛素",
        "胃镜检查显示有胃炎，医生开了奥美拉唑"
    ]
    
    print("\n实体抽取测试:")
    print("-" * 70)
    
    for text in test_texts:
        print(f"\n原文: {text}")
        details = matcher.search_with_details(text)
        
        if details["total_matches"] > 0:
            print(f"  找到 {details['total_matches']} 个医疗实体:")
            for entity_type, entities in details["entities_by_type"].items():
                entity_names = [e["entity"] for e in entities]
                print(f"    [{entity_type}]: {', '.join(entity_names)}")
        else:
            print("  未找到医疗实体")
    
    print("\n" + "=" * 70)
    print("第二部分: 知识图谱构建演示")
    print("=" * 70)
    
    print("\n注意: 以下演示需要 Neo4j 数据库正在运行")
    print("请确保 Neo4j 已启动，且配置正确")
    
    try:
        print("\n测试数据库连接...")
        if test_connection(config):
            print("\n数据库连接成功!")
            
            with GraphPipeline(config) as pipeline:
                print("\n1. 创建索引...")
                pipeline.create_indexes()
                print("   索引创建完成")
                
                print("\n2. 准备示例数据...")
                triples = load_sample_triples()
                print(f"   准备了 {len(triples)} 个三元组")
                
                print("\n3. 导入数据...")
                result = pipeline.import_from_triples(triples, create_indexes=False)
                
                if result.success:
                    print("   导入成功!")
                    
                    if result.import_statistics:
                        stats = result.import_statistics
                        print(f"   - 节点: 创建 {stats.nodes_created}, 更新 {stats.nodes_updated}")
                        print(f"   - 关系: 创建 {stats.relationships_created}, 更新 {stats.relationships_updated}")
                    
                    if result.graph_statistics:
                        graph_stats = result.graph_statistics
                        print(f"\n4. 图谱统计:")
                        print(f"   - 总节点数: {graph_stats.get('total_nodes', 0)}")
                        print(f"   - 总关系数: {graph_stats.get('total_relationships', 0)}")
                        
                        node_labels = graph_stats.get('node_labels', {})
                        if node_labels:
                            print(f"   - 节点类型分布:")
                            for label, count in node_labels.items():
                                print(f"     {label}: {count}")
                        
                        rel_types = graph_stats.get('relationship_types', {})
                        if rel_types:
                            print(f"   - 关系类型分布:")
                            for rel_type, count in rel_types.items():
                                print(f"     {rel_type}: {count}")
                    
                    print("\n5. 测试实体匹配与图谱查询结合...")
                    query_text = "我最近头痛而且失眠，可能是什么问题？"
                    print(f"\n   用户输入: {query_text}")
                    
                    entities = pipeline.extract_entities(query_text)
                    print(f"   抽取实体: {entities}")
                    
                    if entities:
                        print("\n   在图谱中查询相关信息...")
                        for entity_name, entity_type in entities:
                            print(f"\n   查询 '{entity_name}' ({entity_type}):")
                            
                            if entity_type == "症状":
                                query = """
                                MATCH (s:Symptom {name: $name})<-[:HAS_SYMPTOM]-(d:Disease)
                                RETURN d.name AS disease, s.name AS symptom
                                """
                                results = pipeline.query_graph(query, {"name": entity_name})
                                
                                if results:
                                    print(f"     可能的疾病:")
                                    for r in results:
                                        print(f"       - {r['disease']}")
                                else:
                                    print(f"     未找到相关疾病")
                            
                            elif entity_type == "疾病":
                                query = """
                                MATCH (d:Disease {name: $name})-[:HAS_SYMPTOM]->(s:Symptom)
                                RETURN d.name AS disease, COLLECT(s.name) AS symptoms
                                """
                                results = pipeline.query_graph(query, {"name": entity_name})
                                
                                if results:
                                    for r in results:
                                        print(f"     症状: {', '.join(r['symptoms'])}")
                    
                else:
                    print(f"   导入失败: {result.message}")
        else:
            print("\n数据库连接失败!")
            print("请确保:")
            print("  1. Neo4j 已启动")
            print("  2. 配置的 URI、用户名、密码正确")
            print("  3. 数据库正在运行")
            
    except Exception as e:
        print(f"\n发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("演示完成!")
    print("=" * 70)


def get_database_info():
    config = Neo4jConfig()
    
    print("=" * 70)
    print("数据库信息查询")
    print("=" * 70)
    
    try:
        with Neo4jConnection(config) as conn:
            info = conn.get_database_info()
            print(f"\nURI: {info.get('uri', 'N/A')}")
            print(f"数据库: {info.get('database', 'N/A')}")
            print(f"节点数: {info.get('node_count', 0)}")
            print(f"关系数: {info.get('relationship_count', 0)}")
            print(f"标签数: {info.get('label_count', 0)}")
    except Exception as e:
        print(f"\n连接失败: {e}")
        print("\n请确保:")
        print("  1. Neo4j 已启动")
        print("  2. 配置正确的连接信息")
        print("\n可以通过环境变量配置:")
        print("  NEO4J_URI=bolt://localhost:7687")
        print("  NEO4J_USERNAME=neo4j")
        print("  NEO4J_PASSWORD=your_password")


if __name__ == "__main__":
    run_demo()
