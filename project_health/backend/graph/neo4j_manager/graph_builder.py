import json
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import logging
from py2neo import Node, Relationship, Subgraph
from py2neo.errors import Neo4jError

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'nlp'))

from entity_relation.entity_relation_definition import (
    Entity, Relation, Triple, EntityType, RelationType
)
from connection import Neo4jConnection
from config import Neo4jConfig


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ImportStatistics:
    total_nodes: int = 0
    total_relationships: int = 0
    nodes_created: int = 0
    nodes_updated: int = 0
    relationships_created: int = 0
    relationships_updated: int = 0
    errors: List[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_nodes": self.total_nodes,
            "total_relationships": self.total_relationships,
            "nodes_created": self.nodes_created,
            "nodes_updated": self.nodes_updated,
            "relationships_created": self.relationships_created,
            "relationships_updated": self.relationships_updated,
            "error_count": len(self.errors),
            "errors": self.errors[:10]
        }


class GraphBuilder:
    def __init__(self, connection: Optional[Neo4jConnection] = None, 
                 config: Optional[Neo4jConfig] = None):
        self.connection = connection if connection else Neo4jConnection(config)
        self.statistics = ImportStatistics()
        self._batch_size = 100
    
    def connect(self) -> bool:
        return self.connection.connect()
    
    def disconnect(self):
        self.connection.disconnect()
    
    def _create_node_dict(self, entity: Entity) -> Dict[str, Any]:
        node_props = {
            "id": entity.id,
            "name": entity.name,
            "aliases": entity.aliases,
            "description": entity.description
        }
        
        if entity.properties:
            node_props.update(entity.properties)
        
        return {k: v for k, v in node_props.items() if v is not None and v != "" and v != []}
    
    def create_node(self, entity: Entity) -> Tuple[bool, str]:
        if not self.connection.is_connected:
            return False, "未连接到数据库"
        
        try:
            label = entity.entity_type.value
            node_props = self._create_node_dict(entity)
            
            query = f"""
            MERGE (n:{label} {{id: $id}})
            ON CREATE SET n = $properties
            ON MATCH SET n = $properties
            RETURN n, 
                   CASE WHEN NOT EXISTS(n.name) THEN 'created' ELSE 'updated' END AS operation
            """
            
            result = self.connection.run_query_single(
                query, 
                {"id": entity.id, "properties": node_props}
            )
            
            if result:
                if result["operation"] == "created":
                    self.statistics.nodes_created += 1
                else:
                    self.statistics.nodes_updated += 1
                return True, f"节点 {entity.name} ({entity.id}) 已{result['operation']}"
            else:
                return False, "执行查询失败"
                
        except Exception as e:
            error_msg = f"创建节点失败 {entity.name}: {str(e)}"
            logger.error(error_msg)
            self.statistics.errors.append(error_msg)
            return False, error_msg
    
    def create_nodes_batch(self, entities: List[Entity]) -> ImportStatistics:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        logger.info(f"开始批量创建节点，共 {len(entities)} 个节点")
        self.statistics.total_nodes = len(entities)
        
        for i in range(0, len(entities), self._batch_size):
            batch = entities[i:i + self._batch_size]
            logger.info(f"处理第 {i + 1}-{min(i + self._batch_size, len(entities))} 个节点")
            
            for entity in batch:
                self.create_node(entity)
        
        logger.info(f"节点创建完成: 创建 {self.statistics.nodes_created}, 更新 {self.statistics.nodes_updated}")
        return self.statistics
    
    def create_relationship(self, subject_id: str, predicate: str, 
                           object_id: str, properties: Dict[str, Any] = None) -> Tuple[bool, str]:
        if not self.connection.is_connected:
            return False, "未连接到数据库"
        
        try:
            rel_props = properties or {}
            
            query = f"""
            MATCH (s {{id: $subject_id}}), (o {{id: $object_id}})
            MERGE (s)-[r:{predicate}]->(o)
            ON CREATE SET r = $properties
            ON MATCH SET r = $properties
            RETURN r,
                   CASE WHEN NOT EXISTS(r.confidence) THEN 'created' ELSE 'updated' END AS operation
            """
            
            result = self.connection.run_query_single(
                query,
                {
                    "subject_id": subject_id,
                    "object_id": object_id,
                    "properties": rel_props
                }
            )
            
            if result:
                if result["operation"] == "created":
                    self.statistics.relationships_created += 1
                else:
                    self.statistics.relationships_updated += 1
                return True, f"关系 {predicate} 已{result['operation']}"
            else:
                return False, "未找到匹配的节点"
                
        except Exception as e:
            error_msg = f"创建关系失败 {subject_id} -[{predicate}]-> {object_id}: {str(e)}"
            logger.error(error_msg)
            self.statistics.errors.append(error_msg)
            return False, error_msg
    
    def create_relationships_batch(self, triples: List[Triple]) -> ImportStatistics:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        logger.info(f"开始批量创建关系，共 {len(triples)} 个关系")
        self.statistics.total_relationships = len(triples)
        
        for i in range(0, len(triples), self._batch_size):
            batch = triples[i:i + self._batch_size]
            logger.info(f"处理第 {i + 1}-{min(i + self._batch_size, len(triples))} 个关系")
            
            for triple in batch:
                rel_props = {
                    "confidence": triple.confidence,
                    "source": triple.source
                }
                
                self.create_relationship(
                    subject_id=triple.subject.id,
                    predicate=triple.predicate.value,
                    object_id=triple.object.id,
                    properties=rel_props
                )
        
        logger.info(f"关系创建完成: 创建 {self.statistics.relationships_created}, 更新 {self.statistics.relationships_updated}")
        return self.statistics
    
    def import_from_triples(self, triples: List[Triple]) -> ImportStatistics:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        logger.info("开始从三元组导入知识图谱")
        
        entities = set()
        for triple in triples:
            entities.add(triple.subject)
            entities.add(triple.object)
        
        entities_list = list(entities)
        self.create_nodes_batch(entities_list)
        
        self.create_relationships_batch(triples)
        
        return self.statistics
    
    def import_from_json(self, json_path: str) -> ImportStatistics:
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"数据文件不存在: {json_path}")
        
        logger.info(f"从 JSON 文件导入: {json_path}")
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        entities_data = data.get("entities", [])
        triples_data = data.get("triples", [])
        
        entities = []
        for ed in entities_data:
            try:
                entity = Entity(
                    id=ed["id"],
                    name=ed["name"],
                    entity_type=EntityType(ed["entity_type"]),
                    properties=ed.get("properties", {}),
                    aliases=ed.get("aliases", []),
                    description=ed.get("description", "")
                )
                entities.append(entity)
            except Exception as e:
                logger.warning(f"解析实体失败: {e}")
        
        triples = []
        entity_map = {e.id: e for e in entities}
        
        for td in triples_data:
            try:
                subject_data = td.get("subject", {})
                object_data = td.get("object", {})
                
                subject_id = subject_data.get("id")
                object_id = object_data.get("id")
                
                if subject_id not in entity_map or object_id not in entity_map:
                    logger.warning(f"三元组中存在未识别的实体: {subject_id} -> {object_id}")
                    continue
                
                triple = Triple(
                    subject=entity_map[subject_id],
                    predicate=RelationType(td["predicate"]),
                    object=entity_map[object_id],
                    confidence=td.get("confidence", 1.0),
                    source=td.get("source", "")
                )
                triples.append(triple)
            except Exception as e:
                logger.warning(f"解析三元组失败: {e}")
        
        return self.import_from_triples(triples)
    
    def create_indexes(self) -> bool:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        logger.info("创建数据库索引...")
        
        labels = [
            "Disease", "Symptom", "Drug", "Department", "Examination",
            "Treatment", "Cause", "Prevention", "Complication",
            "MedicalDevice", "Patient", "Doctor", "Hospital"
        ]
        
        for label in labels:
            self.connection.create_unique_constraint(label, "id")
            self.connection.create_index(label, "name")
        
        logger.info("索引创建完成")
        return True
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        node_count_query = """
        MATCH (n)
        RETURN COUNT(n) AS total_nodes,
               COLLECT(DISTINCT labels(n)) AS all_labels
        """
        
        label_count_query = """
        MATCH (n)
        UNWIND labels(n) AS label
        RETURN label, COUNT(n) AS count
        ORDER BY count DESC
        """
        
        rel_count_query = """
        MATCH ()-[r]->()
        RETURN COUNT(r) AS total_relationships,
               COLLECT(DISTINCT type(r)) AS all_relationship_types
        """
        
        rel_type_count_query = """
        MATCH ()-[r]->()
        RETURN type(r) AS rel_type, COUNT(r) AS count
        ORDER BY count DESC
        """
        
        try:
            node_result = self.connection.run_query_single(node_count_query)
            label_result = self.connection.run_query(label_count_query)
            rel_result = self.connection.run_query_single(rel_count_query)
            rel_type_result = self.connection.run_query(rel_type_count_query)
            
            return {
                "total_nodes": node_result.get("total_nodes", 0) if node_result else 0,
                "total_relationships": rel_result.get("total_relationships", 0) if rel_result else 0,
                "node_labels": {r["label"]: r["count"] for r in label_result},
                "relationship_types": {r["rel_type"]: r["count"] for r in rel_type_result}
            }
        except Exception as e:
            logger.error(f"获取图谱统计信息失败: {e}")
            return {"error": str(e)}
    
    def clear_graph(self) -> bool:
        if not self.connection.is_connected:
            raise ConnectionError("未连接到数据库")
        
        logger.warning("正在清空知识图谱...")
        return self.connection.clear_database()
    
    def reset_statistics(self):
        self.statistics = ImportStatistics()


def load_sample_triples() -> List[Triple]:
    from entity_relation.entity_relation_definition import Entity, RelationType, Triple
    
    disease = Entity(
        id="DIS_000001",
        name="感冒",
        entity_type=EntityType.DISEASE,
        aliases=["上呼吸道感染"],
        description="常见的上呼吸道感染疾病"
    )
    
    symptom1 = Entity(
        id="SYM_000001",
        name="发热",
        entity_type=EntityType.SYMPTOM,
        description="体温升高"
    )
    
    symptom2 = Entity(
        id="SYM_000002",
        name="头痛",
        entity_type=EntityType.SYMPTOM,
        description="头部疼痛"
    )
    
    drug1 = Entity(
        id="DRG_000001",
        name="布洛芬",
        entity_type=EntityType.DRUG,
        description="非甾体抗炎药"
    )
    
    department = Entity(
        id="DEP_000001",
        name="内科",
        entity_type=EntityType.DEPARTMENT,
        description="综合内科"
    )
    
    triples = [
        Triple(
            subject=disease,
            predicate=RelationType.HAS_SYMPTOM,
            object=symptom1,
            source="示例数据"
        ),
        Triple(
            subject=disease,
            predicate=RelationType.HAS_SYMPTOM,
            object=symptom2,
            source="示例数据"
        ),
        Triple(
            subject=disease,
            predicate=RelationType.RECOMMENDED_DRUG,
            object=drug1,
            source="示例数据"
        ),
        Triple(
            subject=drug1,
            predicate=RelationType.TREATS,
            object=disease,
            source="示例数据"
        ),
        Triple(
            subject=disease,
            predicate=RelationType.BELONGS_TO_DEPARTMENT,
            object=department,
            source="示例数据"
        )
    ]
    
    return triples


def demo():
    print("=" * 70)
    print("知识图谱构建演示")
    print("=" * 70)
    
    builder = GraphBuilder()
    
    try:
        print("\n1. 连接数据库...")
        builder.connect()
        print("   连接成功!")
        
        print("\n2. 创建索引...")
        builder.create_indexes()
        print("   索引创建完成!")
        
        print("\n3. 准备示例数据...")
        triples = load_sample_triples()
        print(f"   准备了 {len(triples)} 个三元组")
        
        print("\n4. 导入数据...")
        stats = builder.import_from_triples(triples)
        print(f"   导入完成:")
        print(f"     - 节点: 创建 {stats.nodes_created}, 更新 {stats.nodes_updated}")
        print(f"     - 关系: 创建 {stats.relationships_created}, 更新 {stats.relationships_updated}")
        
        print("\n5. 查询图谱统计...")
        graph_stats = builder.get_graph_statistics()
        print(f"   总节点数: {graph_stats.get('total_nodes', 0)}")
        print(f"   总关系数: {graph_stats.get('total_relationships', 0)}")
        print(f"   节点类型分布: {graph_stats.get('node_labels', {})}")
        print(f"   关系类型分布: {graph_stats.get('relationship_types', {})}")
        
        print("\n" + "=" * 70)
        print("演示完成!")
        print("=" * 70)
        
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        builder.disconnect()


if __name__ == "__main__":
    demo()
