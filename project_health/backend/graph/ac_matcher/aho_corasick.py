import sys
import os
from typing import List, Dict, Any, Tuple, Optional, Set
from dataclasses import dataclass
from collections import deque
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AC_AVAILABLE = False
try:
    import ahocorasick
    AC_AVAILABLE = True
    logger.info("使用 pyahocorasick 库")
except ImportError:
    logger.warning("pyahocorasick 库未安装，使用手写 AC 自动机实现")


@dataclass
class MatchResult:
    entity: str
    entity_type: str
    start_index: int
    end_index: int
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entity": self.entity,
            "entity_type": self.entity_type,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "confidence": self.confidence
        }


class ACNode:
    def __init__(self):
        self.children: Dict[str, 'ACNode'] = {}
        self.fail: 'ACNode' = None
        self.output: List[Tuple[str, str]] = []


class HandwrittenACAutomaton:
    def __init__(self):
        self.root = ACNode()
        self._built = False
        self._entity_map: Dict[str, str] = {}
    
    def add_word(self, word: str, entity_type: str = "unknown"):
        if not word:
            return
        
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = ACNode()
            node = node.children[char]
        
        if (word, entity_type) not in node.output:
            node.output.append((word, entity_type))
        
        self._entity_map[word] = entity_type
        self._built = False
    
    def add_words(self, words: List[Tuple[str, str]]):
        for word, entity_type in words:
            self.add_word(word, entity_type)
    
    def build(self):
        if self._built:
            return
        
        queue = deque()
        
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)
        
        while queue:
            current_node = queue.popleft()
            
            for char, child_node in current_node.children.items():
                fail_node = current_node.fail
                
                while fail_node is not None and char not in fail_node.children:
                    fail_node = fail_node.fail
                
                if fail_node is None:
                    child_node.fail = self.root
                else:
                    child_node.fail = fail_node.children.get(char, self.root)
                
                if child_node.fail.output:
                    child_node.output.extend(child_node.fail.output)
                
                queue.append(child_node)
        
        self._built = True
    
    def search(self, text: str) -> List[MatchResult]:
        if not self._built:
            self.build()
        
        results = []
        current_node = self.root
        
        for index, char in enumerate(text):
            while current_node is not None and char not in current_node.children:
                current_node = current_node.fail
            
            if current_node is None:
                current_node = self.root
                continue
            
            current_node = current_node.children[char]
            
            for word, entity_type in current_node.output:
                start_index = index - len(word) + 1
                result = MatchResult(
                    entity=word,
                    entity_type=entity_type,
                    start_index=start_index,
                    end_index=index + 1
                )
                results.append(result)
        
        return self._filter_overlapping(results)
    
    def _filter_overlapping(self, results: List[MatchResult]) -> List[MatchResult]:
        if not results:
            return []
        
        results.sort(key=lambda x: (x.start_index, -x.end_index))
        
        filtered = []
        last_end = -1
        
        for result in results:
            if result.start_index >= last_end:
                filtered.append(result)
                last_end = result.end_index
        
        return filtered
    
    def get_entity_types(self) -> Set[str]:
        return set(self._entity_map.values())
    
    def get_entities_by_type(self, entity_type: str) -> List[str]:
        return [word for word, et in self._entity_map.items() if et == entity_type]
    
    def size(self) -> int:
        return len(self._entity_map)


class LibraryACAutomaton:
    def __init__(self):
        self.automaton = ahocorasick.Automaton()
        self._entity_map: Dict[str, str] = {}
        self._built = False
    
    def add_word(self, word: str, entity_type: str = "unknown"):
        if not word:
            return
        
        if word not in self._entity_map:
            self.automaton.add_word(word, (word, entity_type))
            self._entity_map[word] = entity_type
            self._built = False
    
    def add_words(self, words: List[Tuple[str, str]]):
        for word, entity_type in words:
            self.add_word(word, entity_type)
    
    def build(self):
        if not self._built:
            self.automaton.make_automaton()
            self._built = True
    
    def search(self, text: str) -> List[MatchResult]:
        if not self._built:
            self.build()
        
        results = []
        
        for end_index, (word, entity_type) in self.automaton.iter(text):
            start_index = end_index - len(word) + 1
            result = MatchResult(
                entity=word,
                entity_type=entity_type,
                start_index=start_index,
                end_index=end_index + 1
            )
            results.append(result)
        
        return self._filter_overlapping(results)
    
    def _filter_overlapping(self, results: List[MatchResult]) -> List[MatchResult]:
        if not results:
            return []
        
        results.sort(key=lambda x: (x.start_index, -x.end_index))
        
        filtered = []
        last_end = -1
        
        for result in results:
            if result.start_index >= last_end:
                filtered.append(result)
                last_end = result.end_index
        
        return filtered
    
    def get_entity_types(self) -> Set[str]:
        return set(self._entity_map.values())
    
    def get_entities_by_type(self, entity_type: str) -> List[str]:
        return [word for word, et in self._entity_map.items() if et == entity_type]
    
    def size(self) -> int:
        return len(self._entity_map)


def get_default_medical_entities() -> Dict[str, List[str]]:
    return {
        "疾病": [
            "感冒", "高血压", "糖尿病", "冠心病", "胃炎", "肺炎", "肝炎",
            "哮喘", "支气管炎", "肺气肿", "肺结核", "肺癌", "胃癌", "肝癌",
            "乳腺癌", "白血病", "淋巴瘤", "贫血", "中风", "脑梗塞", "脑出血",
            "帕金森", "老年痴呆", "阿尔茨海默病", "抑郁症", "焦虑症", "失眠",
            "关节炎", "风湿性关节炎", "痛风", "骨质疏松", "甲亢", "甲减",
            "肾炎", "肾结石", "肾衰竭", "膀胱炎", "前列腺炎", "阴道炎",
            "宫颈炎", "盆腔炎", "子宫肌瘤", "卵巢囊肿", "月经不调", "痛经",
            "更年期综合征", "痤疮", "湿疹", "皮炎", "荨麻疹", "银屑病",
            "白癜风", "近视", "远视", "散光", "白内障", "青光眼", "结膜炎",
            "角膜炎", "鼻炎", "鼻窦炎", "咽炎", "喉炎", "扁桃体炎", "中耳炎",
            "牙周炎", "牙龈炎", "龋齿", "口腔溃疡", "手足口病", "水痘",
            "麻疹", "腮腺炎", "艾滋病", "梅毒", "淋病"
        ],
        "症状": [
            "发热", "发烧", "头痛", "头晕", "眩晕", "咳嗽", "咳痰", "咯血",
            "呼吸困难", "胸闷", "胸痛", "心悸", "心慌", "水肿", "浮肿",
            "乏力", "疲劳", "消瘦", "肥胖", "食欲不振", "恶心", "呕吐",
            "呕血", "腹痛", "腹胀", "腹泻", "便秘", "便血", "黑便",
            "黄疸", "贫血", "出血", "血尿", "蛋白尿", "少尿", "多尿",
            "尿频", "尿急", "尿痛", "尿失禁", "尿潴留", "腰痛", "关节痛",
            "肌肉痛", "神经痛", "皮疹", "瘙痒", "皮肤发红", "淋巴结肿大",
            "甲状腺肿大", "视力模糊", "视力下降", "复视", "失明", "眼痛",
            "畏光", "流泪", "耳鸣", "耳聋", "耳痛", "鼻塞", "流涕",
            "鼻出血", "嗅觉减退", "咽痛", "吞咽困难", "声音嘶哑", "失语",
            "感觉障碍", "运动障碍", "瘫痪", "抽搐", "惊厥", "意识障碍",
            "昏迷", "嗜睡", "谵妄", "幻觉", "妄想", "情绪低落", "焦虑不安",
            "烦躁易怒", "失眠多梦", "多汗", "盗汗", "畏寒", "寒战", "休克"
        ],
        "药物": [
            "阿司匹林", "布洛芬", "对乙酰氨基酚", "扑热息痛", "萘普生",
            "青霉素", "阿莫西林", "氨苄西林", "头孢氨苄", "头孢拉定",
            "头孢呋辛", "头孢曲松", "红霉素", "阿奇霉素", "克拉霉素",
            "四环素", "多西环素", "左氧氟沙星", "环丙沙星", "诺氟沙星",
            "甲硝唑", "替硝唑", "奥硝唑", "氟康唑", "伊曲康唑", "酮康唑",
            "阿昔洛韦", "伐昔洛韦", "奥司他韦", "金刚烷胺", "拉米夫定",
            "恩替卡韦", "替诺福韦", "硝苯地平", "氨氯地平", "非洛地平",
            "尼莫地平", "卡托普利", "依那普利", "贝那普利", "缬沙坦",
            "氯沙坦", "替米沙坦", "厄贝沙坦", "美托洛尔", "比索洛尔",
            "阿替洛尔", "普萘洛尔", "呋塞米", "托拉塞米", "氢氯噻嗪",
            "螺内酯", "氨苯蝶啶", "甘露醇", "甘油果糖", "白蛋白",
            "辛伐他汀", "阿托伐他汀", "瑞舒伐他汀", "普伐他汀",
            "非诺贝特", "苯扎贝特", "二甲双胍", "格列本脲", "格列齐特",
            "格列美脲", "格列吡嗪", "瑞格列奈", "那格列奈", "阿卡波糖",
            "伏格列波糖", "米格列醇", "吡格列酮", "罗格列酮", "胰岛素",
            "门冬胰岛素", "赖脯胰岛素", "甘精胰岛素", "地特胰岛素",
            "奥美拉唑", "兰索拉唑", "泮托拉唑", "雷贝拉唑", "埃索美拉唑",
            "西咪替丁", "雷尼替丁", "法莫替丁", "铝碳酸镁", "枸橼酸铋钾",
            "胶体果胶铋", "硫糖铝", "多潘立酮", "莫沙必利", "伊托必利",
            "甲氧氯普胺", "昂丹司琼", "格拉司琼", "乳果糖", "聚乙二醇",
            "开塞露", "蒙脱石散", "双歧杆菌", "乳酸菌素", "地塞米松",
            "泼尼松", "泼尼松龙", "甲泼尼龙", "氢化可的松", "倍氯米松",
            "布地奈德", "氟替卡松", "氯雷他定", "西替利嗪", "依巴斯汀",
            "扑尔敏", "氯苯那敏", "苯海拉明", "异丙嗪", "赛庚啶", "酮替芬",
            "色甘酸钠", "孟鲁司特", "扎鲁司特", "硝酸甘油", "硝酸异山梨酯",
            "单硝酸异山梨酯", "速效救心丸", "复方丹参滴丸", "麝香保心丸",
            "氯吡格雷", "替格瑞洛", "噻氯匹定", "肝素", "低分子肝素",
            "华法林", "利伐沙班", "阿哌沙班", "达比加群酯", "尿激酶",
            "链激酶", "阿替普酶", "替奈普酶", "依达拉奉", "丁苯酞",
            "奥拉西坦", "胞磷胆碱", "甲钴胺", "维生素B12", "叶酸",
            "维生素B6", "维生素B1", "维生素C", "维生素D", "维生素E",
            "钙片", "葡萄糖酸钙", "碳酸钙", "乳酸钙", "铁剂", "硫酸亚铁",
            "琥珀酸亚铁", "氯化钾", "氯化钠", "葡萄糖", "生理盐水",
            "地西泮", "艾司唑仑", "阿普唑仑", "劳拉西泮", "氯硝西泮",
            "苯巴比妥", "丙戊酸钠", "卡马西平", "苯妥英钠", "奥卡西平",
            "拉莫三嗪", "托吡酯", "加巴喷丁", "普瑞巴林", "左乙拉西坦",
            "左旋多巴", "卡比多巴", "苄丝肼", "苯海索", "金刚烷胺",
            "普拉克索", "罗匹尼罗", "溴隐亭", "司来吉兰", "雷沙吉兰",
            "多奈哌齐", "利斯的明", "加兰他敏", "美金刚", "石杉碱甲",
            "氟西汀", "帕罗西汀", "舍曲林", "氟伏沙明", "西酞普兰",
            "艾司西酞普兰", "文拉法辛", "度洛西汀", "米氮平", "曲唑酮",
            "阿米替林", "氯米帕明", "多塞平", "马普替林", "碳酸锂",
            "喹硫平", "奥氮平", "利培酮", "阿立哌唑", "齐拉西酮", "氯氮平"
        ],
        "科室": [
            "内科", "外科", "妇产科", "儿科", "眼科", "耳鼻喉科", "口腔科",
            "皮肤科", "精神科", "心理科", "肿瘤科", "急诊科", "中医科",
            "针灸科", "康复科", "麻醉科", "放射科", "检验科", "超声科",
            "病理科", "呼吸内科", "心血管内科", "消化内科", "内分泌科",
            "神经内科", "肾内科", "风湿免疫科", "血液内科", "感染病科",
            "骨科", "普外科", "神经外科", "心胸外科", "泌尿外科", "血管外科",
            "整形外科", "烧伤外科", "肛肠外科", "肝胆外科", "胃肠外科",
            "妇科", "产科", "计划生育科", "生殖医学科", "新生儿科",
            "小儿内科", "小儿外科", "儿童保健科", "青光眼科", "白内障科",
            "眼底病科", "眼外伤科", "鼻科", "耳科", "咽喉科", "头颈外科",
            "口腔内科", "口腔外科", "口腔正畸科", "口腔修复科", "口腔种植科",
            "儿童口腔科", "皮肤性病科", "美容皮肤科", "临床心理科",
            "心身医学科", "肿瘤内科", "肿瘤外科", "肿瘤放疗科", "肿瘤化疗科",
            "急诊内科", "急诊外科", "重症医学科", "ICU", "中医内科",
            "中医外科", "中医妇科", "中医儿科", "中医骨伤科", "中医针灸科",
            "中医推拿科", "中医肛肠科", "中医皮肤科", "康复医学科",
            "运动医学科", "理疗科", "疼痛科", "营养科", "临床药学科",
            "静脉用药调配中心", "输血科", "高压氧科", "预防保健科",
            "健康体检科", "老年病科", "全科医学科", "家庭医生科",
            "远程医疗科", "特需医疗科", "国际医疗部"
        ],
        "检查": [
            "血常规", "尿常规", "便常规", "大便常规", "肝功能", "肾功能",
            "电解质", "血糖", "血脂", "心肌酶", "肌钙蛋白", "肌红蛋白",
            "凝血功能", "D-二聚体", "血气分析", "血培养", "痰培养",
            "尿培养", "便培养", "乙肝五项", "乙肝两对半", "丙肝抗体",
            "艾滋病抗体", "HIV抗体", "梅毒抗体", "RPR", "TPPA", "甲状腺功能",
            "甲功五项", "甲功三项", "性激素六项", "肿瘤标志物", "AFP", "CEA",
            "CA125", "CA199", "CA153", "PSA", "自身抗体", "抗核抗体", "ANA",
            "免疫球蛋白", "IgG", "IgA", "IgM", "IgE", "补体", "C3", "C4",
            "淋巴细胞亚群", "CD4", "CD8", "NK细胞", "T细胞亚群", "B细胞",
            "心电图", "ECG", "动态心电图", "Holter", "运动平板试验",
            "心脏超声", "心超", "超声心动图", "血管超声", "颈动脉超声",
            "腹部超声", "B超", "彩超", "泌尿系超声", "妇科超声", "产科超声",
            "甲状腺超声", "乳腺超声", "头颅CT", "脑CT", "胸部CT", "肺CT",
            "腹部CT", "盆腔CT", "脊柱CT", "颈椎CT", "腰椎CT", "四肢CT",
            "关节CT", "CTA", "CT血管造影", "冠脉CTA", "头颅CTA", "肺动脉CTA",
            "CTV", "CT静脉造影", "头颅MRI", "脑MRI", "脊柱MRI", "颈椎MRI",
            "腰椎MRI", "胸椎MRI", "关节MRI", "膝关节MRI", "髋关节MRI",
            "肩关节MRI", "腹部MRI", "盆腔MRI", "肝脏MRI", "胰腺MRI",
            "肾脏MRI", "前列腺MRI", "子宫MRI", "卵巢MRI", "乳腺MRI",
            "MRA", "MR血管造影", "MRV", "MR静脉造影", "MRCP", "磁共振胰胆管造影",
            "MRU", "磁共振尿路造影", "DWI", "弥散加权成像", "PWI", "灌注加权成像",
            "MRS", "磁共振波谱", "fMRI", "功能磁共振", "PET-CT", "正电子发射计算机断层扫描",
            "SPECT", "单光子发射计算机断层扫描", "骨扫描", "骨显像", "甲状腺扫描",
            "心肌灌注显像", "肺通气灌注显像", "肾动态显像", "脑血流灌注显像",
            "胃镜", "上消化道内镜", "结肠镜", "下消化道内镜", "十二指肠镜",
            "胆道镜", "胰管镜", "ERCP", "经内镜逆行胰胆管造影", "胶囊内镜",
            "小肠镜", "超声内镜", "EUS", "膀胱镜", "输尿管镜", "输尿管软镜",
            "肾镜", "经皮肾镜", "PCNL", "宫腔镜", "腹腔镜", "关节镜",
            "膝关节镜", "肩关节镜", "髋关节镜", "鼻窦镜", "鼻内镜", "喉镜",
            "纤维喉镜", "电子喉镜", "支气管镜", "纤支镜", "胸腔镜", "纵隔镜",
            "神经内镜", "脑室镜", "椎间盘镜", "椎间孔镜", "骨髓穿刺", "骨穿",
            "腰椎穿刺", "腰穿", "胸腔穿刺", "胸穿", "腹腔穿刺", "腹穿",
            "心包穿刺", "关节腔穿刺", "淋巴结活检", "肝穿刺活检", "肾穿刺活检",
            "肾穿", "皮肤活检", "前列腺穿刺活检", "乳腺穿刺活检", "肺穿刺活检",
            "经皮肺穿刺", "经皮肝穿刺胆管引流", "PTCD", "经皮肾穿刺造瘘", "PCN",
            "中心静脉置管", "CVC", "PICC", "经外周静脉中心静脉置管", "动脉置管",
            "血液透析", "血透", "腹膜透析", "腹透", "血浆置换", "PE",
            "血液灌流", "HP", "免疫吸附", "IA", "连续性肾脏替代治疗", "CRRT",
            "体外膜肺氧合", "ECMO", "主动脉内球囊反搏", "IABP", "脑电图", "EEG",
            "动态脑电图", "视频脑电图", "肌电图", "EMG", "神经传导速度", "NCV",
            "诱发电位", "EP", "体感诱发电位", "SEP", "听觉诱发电位", "BAEP",
            "视觉诱发电位", "VEP", "事件相关电位", "ERP", "经颅多普勒超声", "TCD",
            "眼底检查", "检眼镜", "眼底照相", "眼底荧光造影", "FFA", "视野检查",
            "视野计", "眼压检查", "眼压计", "验光", "医学验光", "配镜",
            "听力检查", "纯音测听", "声导抗", "听性脑干反应", "ABR", "耳声发射",
            "OAE", "前庭功能检查", "眼震电图", "ENG", "前庭诱发肌源性电位", "VEMP",
            "肺功能检查", "肺功能", "支气管舒张试验", "支气管激发试验", "呼出气一氧化氮",
            "FeNO", "睡眠呼吸监测", "多导睡眠图", "PSG", "胃肠动力检查",
            "食管测压", "肛门直肠测压", "胃酸分泌功能检查", "24小时pH监测",
            "食管阻抗监测", "呼气试验", "碳13呼气试验", "碳14呼气试验",
            "尿素呼气试验", "13C-UBT", "14C-UBT"
        ],
        "治疗": [
            "药物治疗", "保守治疗", "支持治疗", "对症治疗", "病因治疗",
            "手术治疗", "外科治疗", "内科治疗", "放疗", "放射治疗",
            "化疗", "化学治疗", "靶向治疗", "分子靶向治疗", "免疫治疗",
            "生物治疗", "细胞治疗", "干细胞治疗", "CAR-T治疗", "基因治疗",
            "介入治疗", "微创治疗", "内镜治疗", "腔镜治疗", "激光治疗",
            "冷冻治疗", "射频治疗", "微波治疗", "超声治疗", "高能聚焦超声",
            "HIFU", "光动力治疗", "PDT", "热疗", "高温治疗", "冷冻消融",
            "射频消融", "RFA", "微波消融", "MWA", "化学消融", "酒精消融",
            "栓塞治疗", "TAE", "TACE", "肝动脉化疗栓塞", "支气管动脉栓塞",
            "子宫动脉栓塞", "UAE", "放疗", "外照射放疗", "三维适形放疗",
            "3D-CRT", "调强放疗", "IMRT", "图像引导放疗", "IGRT", "立体定向放疗",
            "SBRT", "SRS", "伽马刀", "X刀", "质子治疗", "重离子治疗",
            "近距离放疗", "后装治疗", "粒子植入", "放射性粒子植入",
            "化疗", "全身化疗", "静脉化疗", "口服化疗", "腔内化疗",
            "鞘内化疗", "介入化疗", "动脉灌注化疗", "新辅助化疗", "辅助化疗",
            "姑息化疗", "维持化疗", "节拍化疗", "靶向治疗", "小分子靶向药物",
            "酪氨酸激酶抑制剂", "TKI", "EGFR抑制剂", "ALK抑制剂", "HER2抑制剂",
            "VEGF抑制剂", "mTOR抑制剂", "PARP抑制剂", "CDK4/6抑制剂",
            "免疫治疗", "免疫检查点抑制剂", "PD-1抑制剂", "PD-L1抑制剂",
            "CTLA-4抑制剂", "CAR-T细胞治疗", "嵌合抗原受体T细胞治疗",
            "造血干细胞移植", "骨髓移植", "外周血干细胞移植", "脐血移植",
            "自体移植", "异体移植", "同基因移植", "中医治疗", "中药治疗",
            "中医药治疗", "中西医结合治疗", "针灸治疗", "针刺治疗", "艾灸",
            "拔罐", "刮痧", "推拿治疗", "按摩治疗", "正骨", "牵引治疗",
            "颈椎牵引", "腰椎牵引", "康复治疗", "物理治疗", "PT", "运动治疗",
            "作业治疗", "OT", "言语治疗", "ST", "吞咽治疗", "认知治疗",
            "心理治疗", "心理咨询", "精神治疗", "行为治疗", "认知行为治疗",
            "CBT", "森田治疗", "精神分析治疗", "家庭治疗", "团体治疗",
            "营养治疗", "饮食治疗", "营养支持", "肠内营养", "EN", "肠外营养",
            "PN", "全肠外营养", "TPN", "血液净化", "血液透析", "腹膜透析",
            "血浆置换", "血液灌流", "免疫吸附", "连续性血液净化", "CBP",
            "氧疗", "氧气治疗", "家庭氧疗", "高压氧治疗", "高压氧舱",
            "雾化治疗", "雾化吸入", "气道湿化", "体位引流", "排痰治疗",
            "振动排痰", "机械通气", "呼吸机治疗", "无创通气", "NIV",
            "有创通气", "气管插管", "气管切开", "胸腔闭式引流", "腹腔引流",
            "胆道引流", "T管引流", "尿管引流", "胃管引流", "胃肠减压",
            "伤口换药", "换药", "拆线", "包扎", "固定", "石膏固定",
            "夹板固定", "支具固定", "牵引", "皮肤牵引", "骨牵引",
            "功能锻炼", "康复训练", "运动疗法", "作业疗法", "吞咽训练",
            "言语训练", "认知训练", "平衡训练", "协调训练", "肌力训练",
            "耐力训练", "呼吸训练", "有氧运动", "抗阻运动", "关节活动度训练",
            "ADL训练", "日常生活活动能力训练", "社会参与能力训练",
            "健康教育", "健康指导", "生活方式干预", "饮食控制", "运动指导",
            "戒烟指导", "限酒指导", "心理疏导", "压力管理", "睡眠管理",
            "体重管理", "血糖管理", "血压管理", "血脂管理", "尿酸管理",
            "随访管理", "定期复查", "定期随访", "远程随访", "家庭随访"
        ]
    }


class ACMatcher:
    def __init__(self, use_library: bool = True):
        self.use_library = use_library and AC_AVAILABLE
        
        if self.use_library:
            self.automaton = LibraryACAutomaton()
            logger.info("使用 pyahocorasick 库实现")
        else:
            self.automaton = HandwrittenACAutomaton()
            logger.info("使用手写 AC 自动机实现")
        
        self._load_default_entities()
    
    def _load_default_entities(self):
        default_entities = get_default_medical_entities()
        
        for entity_type, words in default_entities.items():
            for word in words:
                self.automaton.add_word(word, entity_type)
        
        logger.info(f"已加载 {self.automaton.size()} 个默认医疗实体")
    
    def add_entity(self, word: str, entity_type: str = "unknown"):
        self.automaton.add_word(word, entity_type)
    
    def add_entities(self, entities: List[Tuple[str, str]]):
        for word, entity_type in entities:
            self.automaton.add_word(word, entity_type)
    
    def add_entities_from_dict(self, entities_dict: Dict[str, List[str]]):
        for entity_type, words in entities_dict.items():
            for word in words:
                self.automaton.add_word(word, entity_type)
    
    def search(self, text: str) -> List[MatchResult]:
        return self.automaton.search(text)
    
    def search_with_details(self, text: str) -> Dict[str, Any]:
        results = self.search(text)
        
        entities_by_type = {}
        for result in results:
            et = result.entity_type
            if et not in entities_by_type:
                entities_by_type[et] = []
            entities_by_type[et].append({
                "entity": result.entity,
                "start_index": result.start_index,
                "end_index": result.end_index,
                "confidence": result.confidence
            })
        
        return {
            "original_text": text,
            "total_matches": len(results),
            "entities_by_type": entities_by_type,
            "all_matches": [r.to_dict() for r in results]
        }
    
    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        results = self.search(text)
        return [(r.entity, r.entity_type) for r in results]
    
    def get_entity_types(self) -> Set[str]:
        return self.automaton.get_entity_types()
    
    def get_entities_by_type(self, entity_type: str) -> List[str]:
        return self.automaton.get_entities_by_type(entity_type)
    
    def size(self) -> int:
        return self.automaton.size()
    
    def build(self):
        self.automaton.build()


def demo():
    print("=" * 70)
    print("Aho-Corasick 多模式匹配演示")
    print("=" * 70)
    
    matcher = ACMatcher()
    
    print(f"\n已加载 {matcher.size()} 个医疗实体")
    print(f"实体类型: {', '.join(matcher.get_entity_types())}")
    
    test_texts = [
        "我最近头痛而且失眠怎么办",
        "患者出现发热、咳嗽、咳痰等症状，可能是感冒",
        "高血压患者需要长期服用硝苯地平，定期监测血压",
        "糖尿病患者应注意控制血糖，按时注射胰岛素",
        "胃镜检查显示有胃炎，医生开了奥美拉唑",
        "胸部CT检查发现肺部阴影，建议进一步检查",
        "心电图检查显示心肌缺血，可能是冠心病",
        "患者出现腹痛、腹胀、恶心、呕吐等症状"
    ]
    
    print("\n" + "=" * 70)
    print("实体抽取测试")
    print("=" * 70)
    
    for text in test_texts:
        print(f"\n原文: {text}")
        print("-" * 70)
        
        details = matcher.search_with_details(text)
        
        if details["total_matches"] > 0:
            print(f"共找到 {details['total_matches']} 个医疗实体:")
            
            for entity_type, entities in details["entities_by_type"].items():
                entity_names = [e["entity"] for e in entities]
                print(f"  [{entity_type}]: {', '.join(entity_names)}")
            
            print("\n详细位置:")
            for match in details["all_matches"]:
                print(f"  '{match['entity']}' ({match['entity_type']}) "
                      f"位置: {match['start_index']}-{match['end_index']}")
        else:
            print("  未找到医疗实体")
        
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("自定义实体测试")
    print("=" * 70)
    
    custom_text = "新型冠状病毒肺炎患者需要进行核酸检测和胸部CT检查。"
    print(f"\n原文: {custom_text}")
    
    print("\n添加自定义实体前:")
    details = matcher.search_with_details(custom_text)
    if details["total_matches"] > 0:
        for entity_type, entities in details["entities_by_type"].items():
            entity_names = [e["entity"] for e in entities]
            print(f"  [{entity_type}]: {', '.join(entity_names)}")
    else:
        print("  未找到实体")
    
    print("\n添加自定义实体: '新型冠状病毒肺炎', '核酸检测'")
    matcher.add_entity("新型冠状病毒肺炎", "疾病")
    matcher.add_entity("核酸检测", "检查")
    matcher.build()
    
    print("\n添加自定义实体后:")
    details = matcher.search_with_details(custom_text)
    if details["total_matches"] > 0:
        for entity_type, entities in details["entities_by_type"].items():
            entity_names = [e["entity"] for e in entities]
            print(f"  [{entity_type}]: {', '.join(entity_names)}")
    
    print("\n" + "=" * 70)
    print("演示完成!")
    print("=" * 70)


if __name__ == "__main__":
    demo()
