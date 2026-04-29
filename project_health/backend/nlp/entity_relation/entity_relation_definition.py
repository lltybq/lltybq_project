from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class EntityType(Enum):
    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    DEPARTMENT = "Department"
    EXAMINATION = "Examination"
    TREATMENT = "Treatment"
    CAUSE = "Cause"
    PREVENTION = "Prevention"
    COMPLICATION = "Complication"
    MEDICAL_DEVICE = "MedicalDevice"
    PATIENT = "Patient"
    DOCTOR = "Doctor"
    HOSPITAL = "Hospital"


class RelationType(Enum):
    HAS_SYMPTOM = "HAS_SYMPTOM"
    RECOMMENDED_DRUG = "RECOMMENDED_DRUG"
    BELONGS_TO_DEPARTMENT = "BELONGS_TO_DEPARTMENT"
    REQUIRES_EXAMINATION = "REQUIRES_EXAMINATION"
    APPLIES_TREATMENT = "APPLIES_TREATMENT"
    HAS_CAUSE = "HAS_CAUSE"
    HAS_PREVENTION = "HAS_PREVENTION"
    HAS_COMPLICATION = "HAS_COMPLICATION"
    TREATS = "TREATS"
    DIAGNOSES = "DIAGNOSES"
    CAUSED_BY = "CAUSED_BY"
    PREVENTS = "PREVENTS"
    COMPLICATES = "COMPLICATES"
    USES_DEVICE = "USES_DEVICE"
    TREATED_BY = "TREATED_BY"
    DIAGNOSED_BY = "DIAGNOSED_BY"
    LOCATED_AT = "LOCATED_AT"
    WORKS_AT = "WORKS_AT"
    SPECIALIZES_IN = "SPECIALIZES_IN"
    HAS_ALIAS = "HAS_ALIAS"
    CONTRAINDICATED_DRUG = "CONTRAINDICATED_DRUG"
    ADVERSE_EFFECT = "ADVERSE_EFFECT"
    INTERACTS_WITH = "INTERACTS_WITH"
    INDICATED_FOR = "INDICATED_FOR"
    CONTRAINDICATED_FOR = "CONTRAINDICATED_FOR"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    SIMILAR_TO = "SIMILAR_TO"
    DIFFERENT_FROM = "DIFFERENT_FROM"
    PART_OF = "PART_OF"
    CONSISTS_OF = "CONSISTS_OF"


@dataclass
class Entity:
    id: str
    name: str
    entity_type: EntityType
    properties: Dict[str, Any] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "entity_type": self.entity_type.value,
            "properties": self.properties,
            "aliases": self.aliases,
            "description": self.description
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Entity":
        return cls(
            id=data["id"],
            name=data["name"],
            entity_type=EntityType(data["entity_type"]),
            properties=data.get("properties", {}),
            aliases=data.get("aliases", []),
            description=data.get("description", "")
        )


@dataclass
class Relation:
    id: str
    relation_type: RelationType
    start_entity_id: str
    end_entity_id: str
    properties: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "relation_type": self.relation_type.value,
            "start_entity_id": self.start_entity_id,
            "end_entity_id": self.end_entity_id,
            "properties": self.properties,
            "description": self.description
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Relation":
        return cls(
            id=data["id"],
            relation_type=RelationType(data["relation_type"]),
            start_entity_id=data["start_entity_id"],
            end_entity_id=data["end_entity_id"],
            properties=data.get("properties", {}),
            description=data.get("description", "")
        )


@dataclass
class Triple:
    subject: Entity
    predicate: RelationType
    object: Entity
    confidence: float = 1.0
    source: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject.to_dict(),
            "predicate": self.predicate.value,
            "object": self.object.to_dict(),
            "confidence": self.confidence,
            "source": self.source
        }
    
    def to_neo4j_cypher(self) -> str:
        subject_type = self.subject.entity_type.value
        object_type = self.object.entity_type.value
        relation_type = self.predicate.value
        
        subject_props = ", ".join([f"{k}: {self._format_value(v)}" for k, v in self.subject.properties.items()])
        if self.subject.aliases:
            subject_props += f", aliases: {self._format_value(self.subject.aliases)}"
        if self.subject.description:
            subject_props += f", description: {self._format_value(self.subject.description)}"
        
        object_props = ", ".join([f"{k}: {self._format_value(v)}" for k, v in self.object.properties.items()])
        if self.object.aliases:
            object_props += f", aliases: {self._format_value(self.object.aliases)}"
        if self.object.description:
            object_props += f", description: {self._format_value(self.object.description)}"
        
        cypher = f"""
MERGE (s:{subject_type} {{id: '{self.subject.id}'}})
ON CREATE SET s.name = '{self.subject.name}', {subject_props}
ON MATCH SET s.name = '{self.subject.name}', {subject_props}
MERGE (o:{object_type} {{id: '{self.object.id}'}})
ON CREATE SET o.name = '{self.object.name}', {object_props}
ON MATCH SET o.name = '{self.object.name}', {object_props}
MERGE (s)-[r:{relation_type}]->(o)
ON CREATE SET r.confidence = {self.confidence}, r.source = '{self.source}'
ON MATCH SET r.confidence = {self.confidence}, r.source = '{self.source}'
""".strip()
        
        return cypher
    
    def _format_value(self, value) -> str:
        if isinstance(value, str):
            return f"'{value.replace(\"'\", \"\\'\")}'"
        elif isinstance(value, list):
            return f"[{', '.join([self._format_value(v) for v in value])}]"
        elif isinstance(value, bool):
            return str(value).lower()
        else:
            return str(value)


ENTITY_TYPE_CONFIG = {
    EntityType.DISEASE: {
        "name": "疾病",
        "description": "各种疾病和病症",
        "required_properties": ["name"],
        "optional_properties": ["description", "severity", "prevalence", "mortality_rate"],
        "chinese_alias": "疾病"
    },
    EntityType.SYMPTOM: {
        "name": "症状",
        "description": "疾病的表现和症状",
        "required_properties": ["name"],
        "optional_properties": ["description", "severity", "duration"],
        "chinese_alias": "症状"
    },
    EntityType.DRUG: {
        "name": "药物",
        "description": "用于治疗疾病的药物",
        "required_properties": ["name"],
        "optional_properties": ["description", "category", "dosage", "side_effects", "contraindications"],
        "chinese_alias": "药物"
    },
    EntityType.DEPARTMENT: {
        "name": "科室",
        "description": "医院的科室",
        "required_properties": ["name"],
        "optional_properties": ["description", "location", "specialties"],
        "chinese_alias": "科室"
    },
    EntityType.EXAMINATION: {
        "name": "检查",
        "description": "医疗检查和检验",
        "required_properties": ["name"],
        "optional_properties": ["description", "cost", "preparation", "risk"],
        "chinese_alias": "检查"
    },
    EntityType.TREATMENT: {
        "name": "治疗",
        "description": "治疗方法和手段",
        "required_properties": ["name"],
        "optional_properties": ["description", "duration", "cost", "success_rate"],
        "chinese_alias": "治疗"
    },
    EntityType.CAUSE: {
        "name": "病因",
        "description": "疾病的原因",
        "required_properties": ["name"],
        "optional_properties": ["description", "prevalence", "preventable"],
        "chinese_alias": "病因"
    },
    EntityType.PREVENTION: {
        "name": "预防",
        "description": "疾病的预防方法",
        "required_properties": ["name"],
        "optional_properties": ["description", "effectiveness", "cost"],
        "chinese_alias": "预防"
    },
    EntityType.COMPLICATION: {
        "name": "并发症",
        "description": "疾病的并发症",
        "required_properties": ["name"],
        "optional_properties": ["description", "risk", "severity"],
        "chinese_alias": "并发症"
    },
    EntityType.MEDICAL_DEVICE: {
        "name": "医疗器械",
        "description": "医疗设备和器械",
        "required_properties": ["name"],
        "optional_properties": ["description", "category", "manufacturer"],
        "chinese_alias": "医疗器械"
    },
    EntityType.PATIENT: {
        "name": "患者",
        "description": "接受医疗服务的人员",
        "required_properties": ["id"],
        "optional_properties": ["name", "age", "gender", "medical_history"],
        "chinese_alias": "患者"
    },
    EntityType.DOCTOR: {
        "name": "医生",
        "description": "提供医疗服务的人员",
        "required_properties": ["id"],
        "optional_properties": ["name", "title", "specialty", "experience"],
        "chinese_alias": "医生"
    },
    EntityType.HOSPITAL: {
        "name": "医院",
        "description": "提供医疗服务的机构",
        "required_properties": ["name"],
        "optional_properties": ["description", "location", "level", "specialties"],
        "chinese_alias": "医院"
    }
}


RELATION_TYPE_CONFIG = {
    RelationType.HAS_SYMPTOM: {
        "name": "有症状",
        "description": "疾病具有某种症状",
        "domain": EntityType.DISEASE,
        "range": EntityType.SYMPTOM,
        "chinese_alias": "有症状"
    },
    RelationType.RECOMMENDED_DRUG: {
        "name": "推荐药物",
        "description": "推荐用于治疗某种疾病的药物",
        "domain": EntityType.DISEASE,
        "range": EntityType.DRUG,
        "chinese_alias": "推荐药物"
    },
    RelationType.BELONGS_TO_DEPARTMENT: {
        "name": "属于科室",
        "description": "疾病属于某个科室",
        "domain": EntityType.DISEASE,
        "range": EntityType.DEPARTMENT,
        "chinese_alias": "属于科室"
    },
    RelationType.REQUIRES_EXAMINATION: {
        "name": "需要检查",
        "description": "疾病需要进行某种检查",
        "domain": EntityType.DISEASE,
        "range": EntityType.EXAMINATION,
        "chinese_alias": "需要检查"
    },
    RelationType.APPLIES_TREATMENT: {
        "name": "应用治疗",
        "description": "疾病应用某种治疗方法",
        "domain": EntityType.DISEASE,
        "range": EntityType.TREATMENT,
        "chinese_alias": "应用治疗"
    },
    RelationType.HAS_CAUSE: {
        "name": "有病因",
        "description": "疾病有某种原因",
        "domain": EntityType.DISEASE,
        "range": EntityType.CAUSE,
        "chinese_alias": "有病因"
    },
    RelationType.HAS_PREVENTION: {
        "name": "有预防方法",
        "description": "疾病有某种预防方法",
        "domain": EntityType.DISEASE,
        "range": EntityType.PREVENTION,
        "chinese_alias": "有预防方法"
    },
    RelationType.HAS_COMPLICATION: {
        "name": "有并发症",
        "description": "疾病有某种并发症",
        "domain": EntityType.DISEASE,
        "range": EntityType.COMPLICATION,
        "chinese_alias": "有并发症"
    },
    RelationType.TREATS: {
        "name": "治疗",
        "description": "药物/治疗方法治疗某种疾病",
        "domain": EntityType.DRUG,
        "range": EntityType.DISEASE,
        "chinese_alias": "治疗"
    },
    RelationType.DIAGNOSES: {
        "name": "诊断",
        "description": "检查用于诊断某种疾病",
        "domain": EntityType.EXAMINATION,
        "range": EntityType.DISEASE,
        "chinese_alias": "诊断"
    },
    RelationType.CAUSED_BY: {
        "name": "由...引起",
        "description": "疾病由某种原因引起",
        "domain": EntityType.DISEASE,
        "range": EntityType.CAUSE,
        "chinese_alias": "由...引起"
    },
    RelationType.PREVENTS: {
        "name": "预防",
        "description": "预防方法预防某种疾病",
        "domain": EntityType.PREVENTION,
        "range": EntityType.DISEASE,
        "chinese_alias": "预防"
    },
    RelationType.COMPLICATES: {
        "name": "并发症",
        "description": "并发症是某种疾病的并发症",
        "domain": EntityType.COMPLICATION,
        "range": EntityType.DISEASE,
        "chinese_alias": "并发症"
    },
    RelationType.USES_DEVICE: {
        "name": "使用设备",
        "description": "治疗方法使用某种医疗器械",
        "domain": EntityType.TREATMENT,
        "range": EntityType.MEDICAL_DEVICE,
        "chinese_alias": "使用设备"
    },
    RelationType.TREATED_BY: {
        "name": "由...治疗",
        "description": "患者由医生治疗",
        "domain": EntityType.PATIENT,
        "range": EntityType.DOCTOR,
        "chinese_alias": "由...治疗"
    },
    RelationType.DIAGNOSED_BY: {
        "name": "由...诊断",
        "description": "患者由医生诊断",
        "domain": EntityType.PATIENT,
        "range": EntityType.DOCTOR,
        "chinese_alias": "由...诊断"
    },
    RelationType.LOCATED_AT: {
        "name": "位于",
        "description": "科室位于医院",
        "domain": EntityType.DEPARTMENT,
        "range": EntityType.HOSPITAL,
        "chinese_alias": "位于"
    },
    RelationType.WORKS_AT: {
        "name": "工作于",
        "description": "医生工作于医院",
        "domain": EntityType.DOCTOR,
        "range": EntityType.HOSPITAL,
        "chinese_alias": "工作于"
    },
    RelationType.SPECIALIZES_IN: {
        "name": "专长于",
        "description": "医生专长于某个科室",
        "domain": EntityType.DOCTOR,
        "range": EntityType.DEPARTMENT,
        "chinese_alias": "专长于"
    },
    RelationType.HAS_ALIAS: {
        "name": "有别名",
        "description": "实体有别名",
        "domain": None,
        "range": None,
        "chinese_alias": "有别名"
    }
}


def get_entity_type_by_chinese(chinese_name: str) -> Optional[EntityType]:
    for entity_type, config in ENTITY_TYPE_CONFIG.items():
        if config["chinese_alias"] == chinese_name:
            return entity_type
    return None


def get_relation_type_by_chinese(chinese_name: str) -> Optional[RelationType]:
    for relation_type, config in RELATION_TYPE_CONFIG.items():
        if config["chinese_alias"] == chinese_name:
            return relation_type
    return None


def get_all_entity_types() -> List[Dict[str, Any]]:
    result = []
    for entity_type, config in ENTITY_TYPE_CONFIG.items():
        result.append({
            "type": entity_type.value,
            "name": config["name"],
            "chinese_alias": config["chinese_alias"],
            "description": config["description"],
            "required_properties": config["required_properties"],
            "optional_properties": config["optional_properties"]
        })
    return result


def get_all_relation_types() -> List[Dict[str, Any]]:
    result = []
    for relation_type, config in RELATION_TYPE_CONFIG.items():
        result.append({
            "type": relation_type.value,
            "name": config["name"],
            "chinese_alias": config["chinese_alias"],
            "description": config["description"],
            "domain": config["domain"].value if config["domain"] else None,
            "range": config["range"].value if config["range"] else None
        })
    return result
