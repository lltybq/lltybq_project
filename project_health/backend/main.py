import os
import sys
import json
import time
import uuid
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

sys.path.insert(0, os.path.dirname(__file__))

from database.models import ChatLog, UserSession, init_db
from database.session import get_db, get_db_session

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

AC_AVAILABLE = False
NER_AVAILABLE = False
NEO4J_AVAILABLE = False

ac_matcher = None
ner_pipeline = None
graph_builder = None
neo4j_connection = None

try:
    from graph.ac_matcher.aho_corasick import ACMatcher
    AC_AVAILABLE = True
    logger.info("AC 自动机模块加载成功")
except ImportError as e:
    logger.warning(f"AC 自动机模块加载失败: {e}")

try:
    from deep_learning.ner_pipeline import NERPipeline
    NER_AVAILABLE = True
    logger.info("NER 模型模块加载成功")
except ImportError as e:
    logger.warning(f"NER 模型模块加载失败: {e}")

try:
    from graph.neo4j_manager.connection import Neo4jConnection
    from graph.neo4j_manager.config import Neo4jConfig
    NEO4J_AVAILABLE = True
    logger.info("Neo4j 模块加载成功")
except ImportError as e:
    logger.warning(f"Neo4j 模块加载失败: {e}")


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None


class EntityInfo(BaseModel):
    text: str
    entity_type: str
    start: int
    end: int
    source: str
    confidence: float


class GraphQueryResult(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    count: int


class ChatResult(BaseModel):
    user_input: str
    system_response: str
    entities: List[EntityInfo]
    graph_results: Optional[List[GraphQueryResult]] = None
    processing_time_ms: float
    session_id: str


class SystemInfo(BaseModel):
    ac_matcher_available: bool
    ner_model_available: bool
    neo4j_connected: bool
    entity_count: int = 0
    session_id: Optional[str] = None


def init_ac_matcher():
    global ac_matcher
    if AC_AVAILABLE and ac_matcher is None:
        try:
            logger.info("正在初始化 AC 自动机...")
            ac_matcher = ACMatcher()
            logger.info(f"AC 自动机初始化完成，共 {ac_matcher.size()} 个实体")
            return True
        except Exception as e:
            logger.error(f"AC 自动机初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    return ac_matcher is not None


def init_ner_pipeline():
    global ner_pipeline
    if NER_AVAILABLE and ner_pipeline is None:
        try:
            logger.info("正在初始化 NER 模型...")
            ner_pipeline = NERPipeline(
                model_path=None,
                use_ac_matcher=False
            )
            logger.info("NER 模型初始化完成")
            return True
        except Exception as e:
            logger.error(f"NER 模型初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    return ner_pipeline is not None


def init_neo4j():
    global neo4j_connection
    if NEO4J_AVAILABLE and neo4j_connection is None:
        try:
            logger.info("正在初始化 Neo4j 连接...")
            config = Neo4jConfig(
                uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                username=os.getenv("NEO4J_USERNAME", "neo4j"),
                password=os.getenv("NEO4J_PASSWORD", "password")
            )
            neo4j_connection = Neo4jConnection(config)
            neo4j_connection.connect()
            logger.info("Neo4j 连接成功")
            return True
        except Exception as e:
            logger.warning(f"Neo4j 连接失败: {e}，将使用模拟模式")
            return False
    return neo4j_connection is not None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("正在启动医疗知识图谱问答系统...")
    
    logger.info("初始化 SQLite 数据库...")
    init_db()
    logger.info("SQLite 数据库初始化完成")
    
    init_ac_matcher()
    init_ner_pipeline()
    
    try:
        init_neo4j()
    except Exception as e:
        logger.warning(f"Neo4j 初始化失败，继续运行: {e}")
    
    logger.info("医疗知识图谱问答系统启动完成!")
    yield
    
    logger.info("正在关闭医疗知识图谱问答系统...")
    if neo4j_connection and neo4j_connection.is_connected:
        neo4j_connection.disconnect()
    logger.info("系统已关闭")


app = FastAPI(
    title="医疗知识图谱问答系统 API",
    description="基于知识图谱和深度学习的医疗问答系统",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

try:
    app.mount("/static", StaticFiles(directory=DATA_DIR), name="static")
except Exception as e:
    logger.warning(f"静态文件目录挂载失败: {e}")


def extract_entities(text: str) -> List[Dict[str, Any]]:
    entities = []
    
    if ac_matcher is not None:
        try:
            ac_results = ac_matcher.search(text)
            for result in ac_results:
                entities.append({
                    "text": result.entity,
                    "entity_type": result.entity_type,
                    "start": result.start_index,
                    "end": result.end_index,
                    "source": "ac_matcher",
                    "confidence": result.confidence
                })
        except Exception as e:
            logger.error(f"AC 实体提取失败: {e}")
    
    if ner_pipeline is not None:
        try:
            ner_result = ner_pipeline.predict(text)
            for entity in ner_result.entities:
                exists = any(
                    e["start"] == entity.start and 
                    e["end"] == entity.end and 
                    e["text"] == entity.text
                    for e in entities
                )
                if not exists:
                    entities.append({
                        "text": entity.text,
                        "entity_type": entity.entity_type,
                        "start": entity.start,
                        "end": entity.end,
                        "source": "ner_model",
                        "confidence": entity.confidence
                    })
        except Exception as e:
            logger.error(f"NER 实体提取失败: {e}")
    
    entities.sort(key=lambda x: x["start"])
    return entities


def query_knowledge_graph(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    
    if neo4j_connection is None or not neo4j_connection.is_connected:
        logger.warning("Neo4j 未连接，跳过知识图谱查询")
        return results
    
    for entity in entities:
        entity_text = entity["text"]
        entity_type = entity["entity_type"]
        
        try:
            if entity_type in ["疾病", "Disease", "DISEASE"]:
                query = """
                MATCH (d:Disease {name: $name})
                OPTIONAL MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom)
                OPTIONAL MATCH (d)-[:RECOMMENDED_DRUG]->(dr:Drug)
                OPTIONAL MATCH (d)-[:BELONGS_TO_DEPARTMENT]->(de:Department)
                RETURN 
                    d.name AS disease_name,
                    COLLECT(DISTINCT s.name) AS symptoms,
                    COLLECT(DISTINCT dr.name) AS recommended_drugs,
                    COLLECT(DISTINCT de.name) AS departments
                """
                result = neo4j_connection.run_query(query, {"name": entity_text})
                if result:
                    results.append({
                        "entity": entity_text,
                        "entity_type": entity_type,
                        "query_type": "disease_info",
                        "results": result
                    })
            
            elif entity_type in ["症状", "Symptom", "SYMPTOM"]:
                query = """
                MATCH (s:Symptom {name: $name})<-[:HAS_SYMPTOM]-(d:Disease)
                RETURN 
                    s.name AS symptom_name,
                    COLLECT(DISTINCT d.name) AS possible_diseases
                """
                result = neo4j_connection.run_query(query, {"name": entity_text})
                if result:
                    results.append({
                        "entity": entity_text,
                        "entity_type": entity_type,
                        "query_type": "symptom_to_disease",
                        "results": result
                    })
            
            elif entity_type in ["药物", "Drug", "DRUG"]:
                query = """
                MATCH (dr:Drug {name: $name})-[:TREATS]->(d:Disease)
                RETURN 
                    dr.name AS drug_name,
                    COLLECT(DISTINCT d.name) AS treats_diseases
                """
                result = neo4j_connection.run_query(query, {"name": entity_text})
                if result:
                    results.append({
                        "entity": entity_text,
                        "entity_type": entity_type,
                        "query_type": "drug_to_disease",
                        "results": result
                    })
        
        except Exception as e:
            logger.error(f"查询知识图谱失败 ({entity_text}): {e}")
    
    return results


def generate_response(user_input: str, entities: List[Dict[str, Any]], graph_results: List[Dict[str, Any]]) -> str:
    if not entities:
        return "抱歉，我没有理解您的问题。请您描述一下具体的症状或疾病，我会尽力为您解答。"
    
    response_parts = []
    
    entity_types = {}
    for entity in entities:
        etype = entity["entity_type"]
        if etype not in entity_types:
            entity_types[etype] = []
        entity_types[etype].append(entity["text"])
    
    entity_summary = "，".join([f"{t}：{'、'.join(names)}" for t, names in entity_types.items()])
    response_parts.append(f"我理解您提到了 {entity_summary}。")
    
    if graph_results:
        for result in graph_results:
            query_type = result.get("query_type")
            data = result.get("results", [])
            
            if query_type == "disease_info" and data:
                for item in data:
                    disease_name = item.get("disease_name", "未知疾病")
                    symptoms = item.get("symptoms", [])
                    drugs = item.get("recommended_drugs", [])
                    departments = item.get("departments", [])
                    
                    response_parts.append(f"\n关于「{disease_name}」的信息：")
                    if symptoms:
                        response_parts.append(f"  • 常见症状：{'、'.join(symptoms[:5])}")
                    if drugs:
                        response_parts.append(f"  • 推荐药物：{'、'.join(drugs[:5])}")
                    if departments:
                        response_parts.append(f"  • 就诊科室：{'、'.join(departments)}")
            
            elif query_type == "symptom_to_disease" and data:
                for item in data:
                    symptom_name = item.get("symptom_name", "未知症状")
                    diseases = item.get("possible_diseases", [])
                    
                    if diseases:
                        response_parts.append(f"\n根据症状「{symptom_name}」，可能相关的疾病有：")
                        response_parts.append(f"  • {'、'.join(diseases[:5])}")
                        if len(diseases) > 5:
                            response_parts.append(f"  • 等共 {len(diseases)} 种疾病")
            
            elif query_type == "drug_to_disease" and data:
                for item in data:
                    drug_name = item.get("drug_name", "未知药物")
                    diseases = item.get("treats_diseases", [])
                    
                    if diseases:
                        response_parts.append(f"\n药物「{drug_name}」可用于治疗：")
                        response_parts.append(f"  • {'、'.join(diseases[:5])}")
    
    if not graph_results and entities:
        response_parts.append("\n目前知识图谱中暂未包含这些实体的详细信息。")
        response_parts.append("系统正在持续完善中，敬请期待更多功能！")
    
    response_parts.append("\n⚠️ 提示：以上信息仅供参考，如有不适请及时就医。")
    
    return "\n".join(response_parts)


def generate_demo_response(user_input: str, entities: List[Dict[str, Any]]) -> str:
    if not entities:
        return "抱歉，我没有理解您的问题。请您描述一下具体的症状或疾病，我会尽力为您解答。\n\n💡 提示：您可以试试问「我头痛怎么办」「感冒有什么症状」等问题。"
    
    response_parts = []
    
    entity_list = [f"「{e['text']}」({e['entity_type']})" for e in entities]
    response_parts.append(f"我理解您提到了：{'、'.join(entity_list)}")
    
    disease_entities = [e for e in entities if e["entity_type"] in ["疾病", "Disease", "DISEASE"]]
    symptom_entities = [e for e in entities if e["entity_type"] in ["症状", "Symptom", "SYMPTOM"]]
    drug_entities = [e for e in entities if e["entity_type"] in ["药物", "Drug", "DRUG"]]
    
    if disease_entities:
        for disease in disease_entities:
            disease_name = disease["text"]
            response_parts.append(f"\n📋 关于「{disease_name}」的信息（示例）：")
            response_parts.append(f"  • 常见症状：发热、头痛、乏力等（示例）")
            response_parts.append(f"  • 推荐药物：请咨询医生后使用")
            response_parts.append(f"  • 就诊科室：内科、全科等（示例）")
    
    if symptom_entities:
        for symptom in symptom_entities:
            symptom_name = symptom["text"]
            response_parts.append(f"\n🔍 症状「{symptom_name}」可能相关的疾病（示例）：")
            response_parts.append(f"  • 感冒、流感、偏头痛等（示例）")
            response_parts.append(f"  💡 建议：如果症状持续，请及时就医检查")
    
    if drug_entities:
        for drug in drug_entities:
            drug_name = drug["text"]
            response_parts.append(f"\n💊 药物「{drug_name}」（示例）：")
            response_parts.append(f"  • 用途：请遵医嘱使用")
            response_parts.append(f"  • 注意：请在医生指导下用药")
    
    response_parts.append("\n" + "─" * 50)
    response_parts.append("⚠️ 重要提示：")
    response_parts.append("   以上为演示数据，仅供参考。")
    response_parts.append("   连接 Neo4j 数据库后可获取真实知识图谱数据。")
    response_parts.append("   如有身体不适，请及时就医！")
    
    return "\n".join(response_parts)


@app.get("/")
async def root():
    return {
        "message": "医疗知识图谱问答系统 API",
        "version": "1.0.0",
        "endpoints": {
            "POST /api/chat": "发送聊天消息",
            "GET /api/health": "健康检查",
            "GET /api/info": "系统信息"
        }
    }


@app.get("/api/health")
async def health_check():
    neo4j_status = neo4j_connection.is_connected if neo4j_connection else False
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "components": {
            "ac_matcher": ac_matcher is not None,
            "ner_model": ner_pipeline is not None,
            "neo4j": neo4j_status,
            "sqlite": True
        }
    }


@app.get("/api/info")
async def get_system_info():
    entity_count = ac_matcher.size() if ac_matcher else 0
    neo4j_status = neo4j_connection.is_connected if neo4j_connection else False
    
    return {
        "success": True,
        "data": {
            "ac_matcher_available": AC_AVAILABLE and ac_matcher is not None,
            "ner_model_available": NER_AVAILABLE and ner_pipeline is not None,
            "neo4j_connected": neo4j_status,
            "entity_count": entity_count,
            "entity_types": list(ac_matcher.get_entity_types()) if ac_matcher else []
        }
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    raw_request: Request,
    db: Session = Depends(get_db)
):
    start_time = time.time()
    
    user_input = request.message.strip()
    if not user_input:
        raise HTTPException(status_code=400, detail="消息不能为空")
    
    session_id = request.session_id or str(uuid.uuid4())
    
    user_ip = raw_request.client.host if raw_request.client else "unknown"
    
    try:
        entities = extract_entities(user_input)
        
        graph_results = []
        if neo4j_connection and neo4j_connection.is_connected:
            graph_results = query_knowledge_graph(entities)
        
        if neo4j_connection and neo4j_connection.is_connected and graph_results:
            system_response = generate_response(user_input, entities, graph_results)
        else:
            system_response = generate_demo_response(user_input, entities)
        
        processing_time_ms = (time.time() - start_time) * 1000
        
        try:
            chat_log = ChatLog(
                user_input=user_input,
                system_response=system_response,
                entities_extracted=json.dumps(entities, ensure_ascii=False),
                knowledge_graph_result=json.dumps(graph_results, ensure_ascii=False) if graph_results else None,
                processing_time_ms=processing_time_ms,
                session_id=session_id,
                user_ip=user_ip
            )
            db.add(chat_log)
            db.commit()
            logger.info(f"对话已保存到数据库，ID: {chat_log.id}")
        except Exception as e:
            logger.error(f"保存对话日志失败: {e}")
            db.rollback()
        
        return ChatResponse(
            success=True,
            message="处理成功",
            data={
                "user_input": user_input,
                "system_response": system_response,
                "entities": entities,
                "graph_results": graph_results,
                "processing_time_ms": round(processing_time_ms, 2),
                "session_id": session_id
            }
        )
        
    except Exception as e:
        logger.error(f"处理聊天请求失败: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")


@app.get("/api/history/{session_id}")
async def get_chat_history(
    session_id: str,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    try:
        logs = db.query(ChatLog).filter(
            ChatLog.session_id == session_id
        ).order_by(
            ChatLog.created_at.asc()
        ).limit(limit).all()
        
        return {
            "success": True,
            "data": {
                "session_id": session_id,
                "count": len(logs),
                "messages": [log.to_dict() for log in logs]
            }
        }
    except Exception as e:
        logger.error(f"获取聊天历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/history/{session_id}")
async def clear_chat_history(
    session_id: str,
    db: Session = Depends(get_db)
):
    try:
        count = db.query(ChatLog).filter(
            ChatLog.session_id == session_id
        ).delete()
        db.commit()
        
        return {
            "success": True,
            "message": f"已清除 {count} 条历史记录"
        }
    except Exception as e:
        logger.error(f"清除聊天历史失败: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    print("=" * 70)
    print("医疗知识图谱问答系统")
    print("=" * 70)
    print("\n启动服务...")
    print(f"API 地址: http://localhost:8000")
    print(f"文档地址: http://localhost:8000/docs")
    print("\n按 Ctrl+C 停止服务")
    print("=" * 70)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
