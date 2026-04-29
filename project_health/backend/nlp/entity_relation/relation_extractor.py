import json
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from entity_relation_definition import (
    Entity, Relation, Triple,
    EntityType, RelationType,
    ENTITY_TYPE_CONFIG, RELATION_TYPE_CONFIG
)


class EntityFactory:
    def __init__(self):
        self.entity_counter: Dict[EntityType, int] = {}
        self.entity_cache: Dict[Tuple[str, EntityType], Entity] = {}
    
    def _generate_id(self, entity_type: EntityType, name: str) -> str:
        if entity_type not in self.entity_counter:
            self.entity_counter[entity_type] = 0
        self.entity_counter[entity_type] += 1
        
        prefix_map = {
            EntityType.DISEASE: "DIS",
            EntityType.SYMPTOM: "SYM",
            EntityType.DRUG: "DRG",
            EntityType.DEPARTMENT: "DEP",
            EntityType.EXAMINATION: "EXM",
            EntityType.TREATMENT: "TRT",
            EntityType.CAUSE: "CAU",
            EntityType.PREVENTION: "PRV",
            EntityType.COMPLICATION: "CMP",
            EntityType.MEDICAL_DEVICE: "DEV",
            EntityType.PATIENT: "PAT",
            EntityType.DOCTOR: "DOC",
            EntityType.HOSPITAL: "HOS"
        }
        
        prefix = prefix_map.get(entity_type, "ENT")
        count = self.entity_counter[entity_type]
        return f"{prefix}_{count:06d}"
    
    def create_entity(self, name: str, entity_type: EntityType, 
                      properties: Dict[str, Any] = None,
                      aliases: List[str] = None,
                      description: str = "") -> Entity:
        cache_key = (name, entity_type)
        
        if cache_key in self.entity_cache:
            return self.entity_cache[cache_key]
        
        entity_id = self._generate_id(entity_type, name)
        
        entity = Entity(
            id=entity_id,
            name=name,
            entity_type=entity_type,
            properties=properties or {},
            aliases=aliases or [],
            description=description
        )
        
        self.entity_cache[cache_key] = entity
        return entity
    
    def get_entity(self, name: str, entity_type: EntityType) -> Optional[Entity]:
        return self.entity_cache.get((name, entity_type))
    
    def get_all_entities(self) -> List[Entity]:
        return list(self.entity_cache.values())
    
    def get_entities_by_type(self, entity_type: EntityType) -> List[Entity]:
        return [e for e in self.entity_cache.values() if e.entity_type == entity_type]
    
    def clear_cache(self):
        self.entity_cache.clear()
        self.entity_counter.clear()


class RelationExtractor:
    def __init__(self):
        self.entity_factory = EntityFactory()
        self.triples: List[Triple] = []
        self.relation_counter = 0
    
    def _generate_relation_id(self) -> str:
        self.relation_counter += 1
        return f"REL_{self.relation_counter:08d}"
    
    def extract_from_medical_data(self, medical_data_list: List[Dict[str, Any]]) -> List[Triple]:
        print("开始从医疗数据中抽取实体和关系...")
        
        for idx, medical_data in enumerate(medical_data_list):
            print(f"  处理第 {idx + 1}/{len(medical_data_list)} 条数据: {medical_data.get('disease_name', '未知')}")
            
            disease_name = medical_data.get('disease_name', '')
            if not disease_name:
                continue
            
            disease_entity = self.entity_factory.create_entity(
                name=disease_name,
                entity_type=EntityType.DISEASE,
                properties={
                    "source": medical_data.get('source', ''),
                    "original_id": medical_data.get('disease_id', '')
                },
                aliases=medical_data.get('alias', []),
                description=f"{disease_name}的相关信息"
            )
            
            self._extract_department_relations(disease_entity, medical_data)
            self._extract_symptom_relations(disease_entity, medical_data)
            self._extract_drug_relations(disease_entity, medical_data)
            self._extract_cause_relations(disease_entity, medical_data)
            self._extract_treatment_relations(disease_entity, medical_data)
            self._extract_examination_relations(disease_entity, medical_data)
            self._extract_prevention_relations(disease_entity, medical_data)
            self._extract_complication_relations(disease_entity, medical_data)
        
        print(f"抽取完成，共生成 {len(self.triples)} 个三元组")
        return self.triples
    
    def _extract_department_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        departments = medical_data.get('department', [])
        if not departments:
            return
        
        for dept_name in departments:
            if not dept_name:
                continue
            
            dept_entity = self.entity_factory.create_entity(
                name=dept_name,
                entity_type=EntityType.DEPARTMENT,
                description=f"{dept_name}科室"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.BELONGS_TO_DEPARTMENT,
                object=dept_entity,
                source="结构化数据提取"
            )
    
    def _extract_symptom_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        symptoms = medical_data.get('symptoms', [])
        if not symptoms:
            return
        
        for symptom_name in symptoms:
            if not symptom_name:
                continue
            
            symptom_entity = self.entity_factory.create_entity(
                name=symptom_name,
                entity_type=EntityType.SYMPTOM,
                description=f"{symptom_name}症状"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.HAS_SYMPTOM,
                object=symptom_entity,
                source="结构化数据提取"
            )
    
    def _extract_drug_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        drugs = medical_data.get('medications', [])
        if not drugs:
            return
        
        for drug_name in drugs:
            if not drug_name:
                continue
            
            drug_entity = self.entity_factory.create_entity(
                name=drug_name,
                entity_type=EntityType.DRUG,
                description=f"{drug_name}药物"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.RECOMMENDED_DRUG,
                object=drug_entity,
                source="结构化数据提取"
            )
            
            self._create_triple(
                subject=drug_entity,
                predicate=RelationType.TREATS,
                object=disease_entity,
                source="结构化数据提取"
            )
    
    def _extract_cause_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        causes = medical_data.get('causes', [])
        if not causes:
            return
        
        for cause_name in causes:
            if not cause_name:
                continue
            
            cause_entity = self.entity_factory.create_entity(
                name=cause_name,
                entity_type=EntityType.CAUSE,
                description=f"{cause_name}病因"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.HAS_CAUSE,
                object=cause_entity,
                source="结构化数据提取"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.CAUSED_BY,
                object=cause_entity,
                source="结构化数据提取"
            )
    
    def _extract_treatment_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        treatments = medical_data.get('treatment_methods', [])
        if not treatments:
            return
        
        for treatment_name in treatments:
            if not treatment_name:
                continue
            
            treatment_entity = self.entity_factory.create_entity(
                name=treatment_name,
                entity_type=EntityType.TREATMENT,
                description=f"{treatment_name}治疗方法"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.APPLIES_TREATMENT,
                object=treatment_entity,
                source="结构化数据提取"
            )
    
    def _extract_examination_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        examinations = medical_data.get('diagnosis_methods', [])
        if not examinations:
            return
        
        for exam_name in examinations:
            if not exam_name:
                continue
            
            exam_entity = self.entity_factory.create_entity(
                name=exam_name,
                entity_type=EntityType.EXAMINATION,
                description=f"{exam_name}检查方法"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.REQUIRES_EXAMINATION,
                object=exam_entity,
                source="结构化数据提取"
            )
            
            self._create_triple(
                subject=exam_entity,
                predicate=RelationType.DIAGNOSES,
                object=disease_entity,
                source="结构化数据提取"
            )
    
    def _extract_prevention_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        preventions = medical_data.get('prevention_methods', [])
        if not preventions:
            return
        
        for prevention_name in preventions:
            if not prevention_name:
                continue
            
            prevention_entity = self.entity_factory.create_entity(
                name=prevention_name,
                entity_type=EntityType.PREVENTION,
                description=f"{prevention_name}预防方法"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.HAS_PREVENTION,
                object=prevention_entity,
                source="结构化数据提取"
            )
            
            self._create_triple(
                subject=prevention_entity,
                predicate=RelationType.PREVENTS,
                object=disease_entity,
                source="结构化数据提取"
            )
    
    def _extract_complication_relations(self, disease_entity: Entity, medical_data: Dict[str, Any]):
        complications = medical_data.get('complications', [])
        if not complications:
            return
        
        for complication_name in complications:
            if not complication_name:
                continue
            
            complication_entity = self.entity_factory.create_entity(
                name=complication_name,
                entity_type=EntityType.COMPLICATION,
                description=f"{complication_name}并发症"
            )
            
            self._create_triple(
                subject=disease_entity,
                predicate=RelationType.HAS_COMPLICATION,
                object=complication_entity,
                source="结构化数据提取"
            )
    
    def _create_triple(self, subject: Entity, predicate: RelationType, 
                       object: Entity, confidence: float = 1.0,
                       source: str = "") -> Optional[Triple]:
        existing_triples = [
            t for t in self.triples 
            if t.subject.id == subject.id and 
               t.predicate == predicate and 
               t.object.id == object.id
        ]
        
        if existing_triples:
            return None
        
        triple = Triple(
            subject=subject,
            predicate=predicate,
            object=object,
            confidence=confidence,
            source=source
        )
        
        self.triples.append(triple)
        return triple
    
    def get_all_entities(self) -> List[Entity]:
        return self.entity_factory.get_all_entities()
    
    def get_entities_by_type(self, entity_type: EntityType) -> List[Entity]:
        return self.entity_factory.get_entities_by_type(entity_type)
    
    def get_all_triples(self) -> List[Triple]:
        return self.triples
    
    def get_triples_by_relation(self, relation_type: RelationType) -> List[Triple]:
        return [t for t in self.triples if t.predicate == relation_type]
    
    def get_triples_by_subject(self, entity_id: str) -> List[Triple]:
        return [t for t in self.triples if t.subject.id == entity_id]
    
    def get_triples_by_object(self, entity_id: str) -> List[Triple]:
        return [t for t in self.triples if t.object.id == entity_id]
    
    def save_to_json(self, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        data = {
            "entities": [e.to_dict() for e in self.get_all_entities()],
            "triples": [t.to_dict() for t in self.get_all_triples()],
            "statistics": self.get_statistics()
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"数据已保存到: {output_path}")
    
    def save_to_neo4j_format(self, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        cypher_statements = []
        
        for entity in self.get_all_entities():
            cypher = self._entity_to_cypher(entity)
            cypher_statements.append(cypher)
        
        for triple in self.get_all_triples():
            cypher = self._triple_to_cypher(triple)
            cypher_statements.append(cypher)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(cypher_statements))
        
        print(f"Neo4j Cypher 语句已保存到: {output_path}")
    
    def _entity_to_cypher(self, entity: Entity) -> str:
        entity_type = entity.entity_type.value
        props = {
            "id": entity.id,
            "name": entity.name,
            "aliases": entity.aliases,
            "description": entity.description
        }
        props.update(entity.properties)
        
        props_str = ", ".join([
            f"{k}: {self._format_cypher_value(v)}" 
            for k, v in props.items() if v
        ])
        
        return f"MERGE (e:{entity_type} {{id: '{entity.id}'}}) ON CREATE SET {props_str} ON MATCH SET {props_str};"
    
    def _triple_to_cypher(self, triple: Triple) -> str:
        rel_type = triple.predicate.value
        props = {
            "confidence": triple.confidence,
            "source": triple.source
        }
        props_str = ", ".join([
            f"{k}: {self._format_cypher_value(v)}" 
            for k, v in props.items() if v
        ])
        
        return f"""
MATCH (s {{id: '{triple.subject.id}'}}), (o {{id: '{triple.object.id}'}})
MERGE (s)-[r:{rel_type}]->(o)
ON CREATE SET {props_str}
ON MATCH SET {props_str};
""".strip()
    
    def _format_cypher_value(self, value) -> str:
        if isinstance(value, str):
            return f"'{value.replace(\"'\", \"\\'\")}'"
        elif isinstance(value, list):
            return f"[{', '.join([self._format_cypher_value(v) for v in value])}]"
        elif isinstance(value, bool):
            return str(value).lower()
        elif value is None:
            return "null"
        else:
            return str(value)
    
    def get_statistics(self) -> Dict[str, Any]:
        entities = self.get_all_entities()
        triples = self.get_all_triples()
        
        entity_type_counts = {}
        for entity in entities:
            entity_type = entity.entity_type.value
            if entity_type not in entity_type_counts:
                entity_type_counts[entity_type] = 0
            entity_type_counts[entity_type] += 1
        
        relation_type_counts = {}
        for triple in triples:
            rel_type = triple.predicate.value
            if rel_type not in relation_type_counts:
                relation_type_counts[rel_type] = 0
            relation_type_counts[rel_type] += 1
        
        return {
            "total_entities": len(entities),
            "total_triples": len(triples),
            "entity_type_counts": entity_type_counts,
            "relation_type_counts": relation_type_counts
        }
    
    def clear(self):
        self.entity_factory.clear_cache()
        self.triples.clear()
        self.relation_counter = 0


def load_cleaned_data(input_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"数据文件不存在: {input_path}")
    
    if input_path.endswith('.json'):
        with open(input_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    elif input_path.endswith('.csv'):
        df = pd.read_csv(input_path, encoding='utf-8-sig')
        
        def parse_list_field(value):
            if pd.isna(value):
                return []
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                return [item.strip() for item in value.split('、') if item.strip()]
            return []
        
        for col in ['alias', 'department', 'symptoms', 'causes', 'treatment_methods', 
                    'medications', 'prevention_methods', 'diagnosis_methods', 
                    'risk_factors', 'complications']:
            if col in df.columns:
                df[col] = df[col].apply(parse_list_field)
        
        return df.to_dict('records')
    else:
        raise ValueError(f"不支持的文件格式: {input_path}")


def demo():
    print("=" * 60)
    print("关系抽取演示")
    print("=" * 60)
    
    sample_data = [
        {
            "disease_id": "DIS_0001",
            "disease_name": "感冒",
            "alias": ["上呼吸道感染"],
            "department": ["内科", "呼吸内科"],
            "symptoms": ["鼻塞", "流涕", "咳嗽", "咽痛", "发热", "头痛"],
            "causes": ["病毒感染", "受凉", "过度劳累"],
            "treatment_methods": ["休息", "多喝水", "对症治疗"],
            "medications": ["布洛芬", "对乙酰氨基酚", "伪麻黄碱"],
            "prevention_methods": ["加强锻炼", "注意保暖", "避免接触感染者"],
            "diagnosis_methods": ["临床表现", "血常规检查"],
            "risk_factors": ["老年人", "儿童", "免疫力低下者"],
            "complications": ["肺炎", "鼻窦炎", "中耳炎"],
            "source": "医学知识库"
        },
        {
            "disease_id": "DIS_0002",
            "disease_name": "高血压",
            "alias": ["原发性高血压"],
            "department": ["内科", "心血管内科"],
            "symptoms": ["头晕", "头痛", "心悸", "耳鸣"],
            "causes": ["遗传因素", "高盐饮食", "肥胖", "缺乏运动"],
            "treatment_methods": ["生活方式干预", "药物治疗", "定期监测血压"],
            "medications": ["硝苯地平", "氨氯地平", "缬沙坦"],
            "prevention_methods": ["低盐饮食", "控制体重", "适量运动"],
            "diagnosis_methods": ["血压测量", "动态血压监测", "血常规"],
            "risk_factors": ["家族史", "肥胖", "高盐饮食", "吸烟"],
            "complications": ["脑出血", "脑梗死", "心肌梗死", "心力衰竭"],
            "source": "医学知识库"
        }
    ]
    
    extractor = RelationExtractor()
    triples = extractor.extract_from_medical_data(sample_data)
    
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    stats = extractor.get_statistics()
    print(f"实体总数: {stats['total_entities']}")
    print(f"三元组总数: {stats['total_triples']}")
    
    print("\n实体类型分布:")
    for entity_type, count in stats['entity_type_counts'].items():
        print(f"  - {entity_type}: {count}")
    
    print("\n关系类型分布:")
    for rel_type, count in stats['relation_type_counts'].items():
        print(f"  - {rel_type}: {count}")
    
    print("\n" + "=" * 60)
    print("示例三元组")
    print("=" * 60)
    for triple in triples[:10]:
        print(f"{triple.subject.name} --[{triple.predicate.value}]--> {triple.object.name}")
    
    print("\n" + "=" * 60)
    print("示例 Neo4j Cypher 语句")
    print("=" * 60)
    for triple in triples[:3]:
        print(triple.to_neo4j_cypher())
        print("-" * 40)


if __name__ == "__main__":
    demo()
