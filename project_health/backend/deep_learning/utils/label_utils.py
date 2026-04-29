from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import re


MEDICAL_ENTITY_TYPES = {
    "疾病": ["DIS", "Disease"],
    "症状": ["SYM", "Symptom"],
    "药物": ["DRG", "Drug"],
    "科室": ["DEP", "Department"],
    "检查": ["EXM", "Examination"],
    "治疗": ["TRT", "Treatment"],
    "病因": ["CAU", "Cause"],
    "预防": ["PRV", "Prevention"],
    "并发症": ["CMP", "Complication"],
    "医疗器械": ["DEV", "MedicalDevice"],
    "手术": ["SUR", "Surgery"],
    "身体部位": ["BOD", "BodyPart"],
    "时间": ["TIM", "Time"],
    "数量": ["QTY", "Quantity"],
}


BIO_LABELS = [
    "O",
    "B-疾病", "I-疾病",
    "B-症状", "I-症状",
    "B-药物", "I-药物",
    "B-科室", "I-科室",
    "B-检查", "I-检查",
    "B-治疗", "I-治疗",
    "B-病因", "I-病因",
    "B-预防", "I-预防",
    "B-并发症", "I-并发症",
    "B-医疗器械", "I-医疗器械",
    "B-手术", "I-手术",
    "B-身体部位", "I-身体部位",
    "B-时间", "I-时间",
    "B-数量", "I-数量",
]


BIOES_LABELS = [
    "O",
    "B-疾病", "I-疾病", "E-疾病", "S-疾病",
    "B-症状", "I-症状", "E-症状", "S-症状",
    "B-药物", "I-药物", "E-药物", "S-药物",
    "B-科室", "I-科室", "E-科室", "S-科室",
    "B-检查", "I-检查", "E-检查", "S-检查",
    "B-治疗", "I-治疗", "E-治疗", "S-治疗",
    "B-病因", "I-病因", "E-病因", "S-病因",
    "B-预防", "I-预防", "E-预防", "S-预防",
    "B-并发症", "I-并发症", "E-并发症", "S-并发症",
    "B-医疗器械", "I-医疗器械", "E-医疗器械", "S-医疗器械",
    "B-手术", "I-手术", "E-手术", "S-手术",
    "B-身体部位", "I-身体部位", "E-身体部位", "S-身体部位",
    "B-时间", "I-时间", "E-时间", "S-时间",
    "B-数量", "I-数量", "E-数量", "S-数量",
]


@dataclass
class Entity:
    text: str
    entity_type: str
    start: int
    end: int
    score: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "score": self.score
        }


class LabelConverter:
    def __init__(self, label_schema: str = "BIO"):
        self.label_schema = label_schema
        
        if label_schema == "BIO":
            self.labels = BIO_LABELS
        elif label_schema == "BIOES":
            self.labels = BIOES_LABELS
        else:
            raise ValueError(f"Unknown label schema: {label_schema}")
        
        self.label2id = {label: idx for idx, label in enumerate(self.labels)}
        self.id2label = {idx: label for idx, label in enumerate(self.labels)}
        
        self.entity_types = list(MEDICAL_ENTITY_TYPES.keys())
    
    def convert_to_ids(self, labels: List[str]) -> List[int]:
        return [self.label2id.get(label, self.label2id["O"]) for label in labels]
    
    def convert_to_labels(self, ids: List[int]) -> List[str]:
        return [self.id2label.get(idx, "O") for idx in ids]
    
    def get_num_labels(self) -> int:
        return len(self.labels)
    
    def get_entity_types(self) -> List[str]:
        return self.entity_types.copy()


class EntityExtractor:
    def __init__(self, label_schema: str = "BIO"):
        self.label_schema = label_schema
        self.label_converter = LabelConverter(label_schema)
    
    def extract_entities_from_bio(self, 
                                   tokens: List[str], 
                                   labels: List[str]) -> List[Entity]:
        entities = []
        current_entity = None
        
        for idx, (token, label) in enumerate(zip(tokens, labels)):
            if label == "O":
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None
            elif label.startswith("B-"):
                if current_entity is not None:
                    entities.append(current_entity)
                
                entity_type = label[2:]
                current_entity = Entity(
                    text=token,
                    entity_type=entity_type,
                    start=idx,
                    end=idx + 1,
                    score=1.0
                )
            elif label.startswith("I-"):
                entity_type = label[2:]
                if current_entity is not None and current_entity.entity_type == entity_type:
                    current_entity.text += token
                    current_entity.end = idx + 1
                else:
                    if current_entity is not None:
                        entities.append(current_entity)
                    
                    current_entity = Entity(
                        text=token,
                        entity_type=entity_type,
                        start=idx,
                        end=idx + 1,
                        score=1.0
                    )
        
        if current_entity is not None:
            entities.append(current_entity)
        
        return entities
    
    def extract_entities_from_bioes(self,
                                     tokens: List[str],
                                     labels: List[str]) -> List[Entity]:
        entities = []
        buffer = []
        
        for idx, (token, label) in enumerate(zip(tokens, labels)):
            if label == "O":
                if buffer:
                    entity_type = buffer[0][1][2:]
                    text = "".join(t for t, _ in buffer)
                    entities.append(Entity(
                        text=text,
                        entity_type=entity_type,
                        start=buffer[0][2],
                        end=idx,
                        score=1.0
                    ))
                    buffer = []
            elif label.startswith("S-"):
                if buffer:
                    entity_type = buffer[0][1][2:]
                    text = "".join(t for t, _ in buffer)
                    entities.append(Entity(
                        text=text,
                        entity_type=entity_type,
                        start=buffer[0][2],
                        end=idx,
                        score=1.0
                    ))
                    buffer = []
                
                entity_type = label[2:]
                entities.append(Entity(
                    text=token,
                    entity_type=entity_type,
                    start=idx,
                    end=idx + 1,
                    score=1.0
                ))
            elif label.startswith("B-"):
                if buffer:
                    entity_type = buffer[0][1][2:]
                    text = "".join(t for t, _ in buffer)
                    entities.append(Entity(
                        text=text,
                        entity_type=entity_type,
                        start=buffer[0][2],
                        end=idx,
                        score=1.0
                    ))
                
                buffer = [(token, label, idx)]
            elif label.startswith("I-"):
                if buffer:
                    buffer.append((token, label, idx))
                else:
                    entity_type = label[2:]
                    entities.append(Entity(
                        text=token,
                        entity_type=entity_type,
                        start=idx,
                        end=idx + 1,
                        score=1.0
                    ))
            elif label.startswith("E-"):
                if buffer:
                    buffer.append((token, label, idx))
                    entity_type = buffer[0][1][2:]
                    text = "".join(t for t, _ in buffer)
                    entities.append(Entity(
                        text=text,
                        entity_type=entity_type,
                        start=buffer[0][2],
                        end=idx + 1,
                        score=1.0
                    ))
                    buffer = []
                else:
                    entity_type = label[2:]
                    entities.append(Entity(
                        text=token,
                        entity_type=entity_type,
                        start=idx,
                        end=idx + 1,
                        score=1.0
                    ))
        
        if buffer:
            entity_type = buffer[0][1][2:]
            text = "".join(t for t, _ in buffer)
            entities.append(Entity(
                text=text,
                entity_type=entity_type,
                start=buffer[0][2],
                end=len(tokens),
                score=1.0
            ))
        
        return entities
    
    def extract_entities(self,
                         tokens: List[str],
                         labels: List[str]) -> List[Entity]:
        if self.label_schema == "BIO":
            return self.extract_entities_from_bio(tokens, labels)
        elif self.label_schema == "BIOES":
            return self.extract_entities_from_bioes(tokens, labels)
        else:
            return self.extract_entities_from_bio(tokens, labels)
    
    def entities_to_dict(self, entities: List[Entity]) -> List[Dict[str, Any]]:
        return [e.to_dict() for e in entities]


class DataProcessor:
    def __init__(self, label_schema: str = "BIO"):
        self.label_schema = label_schema
        self.label_converter = LabelConverter(label_schema)
        self.entity_extractor = EntityExtractor(label_schema)
    
    @staticmethod
    def char_tokenize(text: str) -> List[str]:
        return list(text)
    
    @staticmethod
    def char_untokenize(tokens: List[str]) -> str:
        return "".join(tokens)
    
    def encode_entities_for_bio(self,
                                 text: str,
                                 entities: List[Entity]) -> Tuple[List[str], List[str]]:
        tokens = self.char_tokenize(text)
        labels = ["O"] * len(tokens)
        
        for entity in entities:
            start = entity.start
            end = entity.end
            entity_type = entity.entity_type
            
            if start < len(labels) and end <= len(labels):
                labels[start] = f"B-{entity_type}"
                for i in range(start + 1, end):
                    labels[i] = f"I-{entity_type}"
        
        return tokens, labels
    
    def encode_entities_for_bioes(self,
                                   text: str,
                                   entities: List[Entity]) -> Tuple[List[str], List[str]]:
        tokens = self.char_tokenize(text)
        labels = ["O"] * len(tokens)
        
        for entity in entities:
            start = entity.start
            end = entity.end
            entity_type = entity.entity_type
            
            length = end - start
            
            if start < len(labels) and end <= len(labels):
                if length == 1:
                    labels[start] = f"S-{entity_type}"
                else:
                    labels[start] = f"B-{entity_type}"
                    for i in range(start + 1, end - 1):
                        labels[i] = f"I-{entity_type}"
                    labels[end - 1] = f"E-{entity_type}"
        
        return tokens, labels
    
    def encode_entities(self,
                        text: str,
                        entities: List[Entity]) -> Tuple[List[str], List[str]]:
        if self.label_schema == "BIO":
            return self.encode_entities_for_bio(text, entities)
        elif self.label_schema == "BIOES":
            return self.encode_entities_for_bioes(text, entities)
        else:
            return self.encode_entities_for_bio(text, entities)
    
    @staticmethod
    def find_entities_in_text(text: str, entities_text: List[str]) -> List[Entity]:
        entities = []
        
        for entity_text in entities_text:
            pattern = re.escape(entity_text)
            for match in re.finditer(pattern, text):
                start = match.start()
                end = match.end()
                
                entity = Entity(
                    text=entity_text,
                    entity_type="未知",
                    start=start,
                    end=end,
                    score=1.0
                )
                entities.append(entity)
        
        entities.sort(key=lambda x: x.start)
        return entities
    
    @staticmethod
    def merge_entities(entities1: List[Entity], entities2: List[Entity]) -> List[Entity]:
        merged = entities1.copy()
        
        for entity in entities2:
            overlap = False
            for existing in merged:
                if not (entity.end <= existing.start or entity.start >= existing.end):
                    overlap = True
                    break
            
            if not overlap:
                merged.append(entity)
        
        merged.sort(key=lambda x: x.start)
        return merged


def get_default_label_converter() -> LabelConverter:
    return LabelConverter("BIO")


def get_default_entity_extractor() -> EntityExtractor:
    return EntityExtractor("BIO")


def get_default_data_processor() -> DataProcessor:
    return DataProcessor("BIO")
