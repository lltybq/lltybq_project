<template>
  <div class="chat-bot-container">
    <div class="chat-header">
      <div class="header-info">
        <el-avatar :size="40" class="bot-avatar">
          <span class="avatar-icon">🤖</span>
        </el-avatar>
        <div class="header-text">
          <span class="bot-name">医疗助手</span>
          <span class="bot-status" :class="statusClass">
            {{ statusText }}
          </span>
        </div>
      </div>
      <div class="header-actions">
        <el-button 
          type="text" 
          @click="clearHistory" 
          :disabled="messages.length === 0"
        >
          <el-icon><Delete /></el-icon>
          清空
        </el-button>
      </div>
    </div>

    <div class="chat-messages" ref="messagesContainer">
      <div v-if="messages.length === 0" class="welcome-section">
        <div class="welcome-icon">💬</div>
        <h3 class="welcome-title">欢迎使用医疗知识图谱问答系统</h3>
        <p class="welcome-desc">我可以帮您解答医疗相关问题，例如：</p>
        <div class="quick-questions">
          <el-tag 
            v-for="(q, index) in quickQuestions" 
            :key="index"
            class="quick-tag"
            @click="sendQuickQuestion(q)"
            effect="plain"
            type="primary"
          >
            {{ q }}
          </el-tag>
        </div>
      </div>

      <div 
        v-for="(msg, index) in messages" 
        :key="index"
        class="message-item"
        :class="msg.role"
      >
        <div class="message-avatar" v-if="msg.role === 'assistant'">
          <el-avatar :size="36">
            <span class="avatar-icon">🤖</span>
          </el-avatar>
        </div>
        
        <div class="message-content-wrapper">
          <div class="message-header" v-if="msg.role === 'assistant'">
            <span class="sender-name">医疗助手</span>
          </div>
          
          <div class="message-content">
            <div class="message-text">
              <template v-if="msg.role === 'user'">
                {{ msg.content }}
              </template>
              <template v-else>
                <div v-if="msg.isTyping" class="typing-indicator">
                  <span class="dot"></span>
                  <span class="dot"></span>
                  <span class="dot"></span>
                </div>
                <div v-else class="response-content">
                  <div class="response-text">{{ msg.content }}</div>
                  
                  <div v-if="msg.entities && msg.entities.length > 0" class="entities-section">
                    <div class="section-title">识别到的实体：</div>
                    <div class="entity-tags">
                      <el-tag 
                        v-for="(entity, idx) in msg.entities" 
                        :key="idx"
                        :type="getEntityTagType(entity.source)"
                        size="small"
                        class="entity-tag"
                      >
                        {{ entity.text }}
                        <span class="entity-type">({{ entity.entity_type }})</span>
                        <span class="entity-source">{{ getSourceLabel(entity.source) }}</span>
                      </el-tag>
                    </div>
                  </div>
                  
                  <div v-if="msg.graphResults && msg.graphResults.length > 0" class="graph-section">
                    <div class="section-title">知识图谱查询结果：</div>
                    <div class="graph-results">
                      <div 
                        v-for="(result, idx) in msg.graphResults" 
                        :key="idx"
                        class="graph-result-item"
                      >
                        <div class="graph-query">
                          <strong>{{ result.entity }}</strong>
                          <span class="query-type">({{ getQueryTypeLabel(result.query_type) }})</span>
                        </div>
                        <div class="graph-data">
                          <pre>{{ JSON.stringify(result.results, null, 2) }}</pre>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              </template>
            </div>
            
            <div class="message-time">
              {{ formatTime(msg.timestamp) }}
              <span v-if="msg.processingTime" class="processing-time">
                ({{ msg.processingTime }}ms)
              </span>
            </div>
          </div>
        </div>
        
        <div class="message-avatar user-avatar" v-if="msg.role === 'user'">
          <el-avatar :size="36" type="primary">
            <el-icon><User /></el-icon>
          </el-avatar>
        </div>
      </div>
      
      <div v-if="isLoading" class="message-item assistant">
        <div class="message-avatar">
          <el-avatar :size="36">
            <span class="avatar-icon">🤖</span>
          </el-avatar>
        </div>
        <div class="message-content-wrapper">
          <div class="message-content">
            <div class="message-text">
              <div class="typing-indicator">
                <span class="dot"></span>
                <span class="dot"></span>
                <span class="dot"></span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="chat-footer">
      <div class="system-status" v-if="systemInfo">
        <el-tag :type="systemInfo.neo4j_connected ? 'success' : 'warning'" size="small">
          图谱: {{ systemInfo.neo4j_connected ? '已连接' : '模拟模式' }}
        </el-tag>
        <el-tag type="info" size="small">
          实体: {{ systemInfo.entity_count }} 个
        </el-tag>
      </div>
      
      <div class="input-area">
        <el-input
          v-model="inputMessage"
          type="textarea"
          :rows="2"
          placeholder="输入您的问题，例如：我头痛怎么办？"
          @keyup.enter.ctrl="sendMessage"
          :disabled="isLoading"
          resize="none"
          class="chat-input"
        />
        <el-button
          type="primary"
          @click="sendMessage"
          :loading="isLoading"
          class="send-button"
          :icon="Promotion"
        >
          发送
        </el-button>
      </div>
      
      <div class="input-hint">
        <span class="hint-text">按 Ctrl + Enter 发送消息</span>
        <span class="hint-separator">|</span>
        <span class="hint-text">
          支持的实体类型：疾病、症状、药物、检查、科室等
        </span>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, nextTick } from 'vue'
import axios from 'axios'
import { ElMessage } from 'element-plus'
import { Delete, User, Promotion } from '@element-plus/icons-vue'

const messagesContainer = ref(null)
const inputMessage = ref('')
const isLoading = ref(false)
const sessionId = ref(null)
const systemInfo = ref(null)
const messages = ref([])

const quickQuestions = [
  '我最近头痛而且失眠怎么办',
  '高血压患者需要服用什么药物',
  '感冒有什么症状',
  '糖尿病应该注意什么'
]

const statusClass = computed(() => {
  if (!systemInfo.value) return 'status-offline'
  return systemInfo.value.neo4j_connected ? 'status-online' : 'status-simulate'
})

const statusText = computed(() => {
  if (!systemInfo.value) return '连接中...'
  if (systemInfo.value.neo4j_connected) return '在线'
  return '模拟模式'
})

const formatTime = (timestamp) => {
  const date = new Date(timestamp)
  return date.toLocaleTimeString('zh-CN', { 
    hour: '2-digit', 
    minute: '2-digit' 
  })
}

const getEntityTagType = (source) => {
  return source === 'ac_matcher' ? 'success' : 'warning'
}

const getSourceLabel = (source) => {
  return source === 'ac_matcher' ? '[AC匹配]' : '[深度学习]'
}

const getQueryTypeLabel = (type) => {
  const labels = {
    'disease_info': '疾病信息',
    'symptom_to_disease': '症状查疾病',
    'drug_to_disease': '药物查疾病'
  }
  return labels[type] || type
}

const scrollToBottom = () => {
  nextTick(() => {
    if (messagesContainer.value) {
      messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
    }
  })
}

const addMessage = (role, content, options = {}) => {
  const message = {
    role,
    content,
    timestamp: Date.now(),
    entities: options.entities || [],
    graphResults: options.graphResults || [],
    processingTime: options.processingTime || null
  }
  messages.value.push(message)
  scrollToBottom()
  return message
}

const fetchSystemInfo = async () => {
  try {
    const response = await axios.get('/api/info')
    if (response.data.success) {
      systemInfo.value = response.data.data
    }
  } catch (error) {
    console.error('获取系统信息失败:', error)
  }
}

const getOrCreateSession = () => {
  if (!sessionId.value) {
    sessionId.value = 'sess_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9)
  }
  return sessionId.value
}

const sendMessage = async () => {
  const text = inputMessage.value.trim()
  if (!text) {
    ElMessage.warning('请输入您的问题')
    return
  }
  
  addMessage('user', text)
  inputMessage.value = ''
  isLoading.value = true
  
  try {
    const response = await axios.post('/api/chat', {
      message: text,
      session_id: getOrCreateSession()
    })
    
    if (response.data.success && response.data.data) {
      const data = response.data.data
      
      const lastMessage = messages.value[messages.value.length - 1]
      if (lastMessage && lastMessage.role === 'user') {
        addMessage('assistant', data.system_response, {
          entities: data.entities,
          graphResults: data.graph_results,
          processingTime: data.processing_time_ms
        })
      }
    } else {
      throw new Error(response.data.message || '请求失败')
    }
  } catch (error) {
    console.error('发送消息失败:', error)
    ElMessage.error('发送消息失败，请稍后重试')
    
    addMessage('assistant', '抱歉，我暂时无法回答您的问题。请稍后重试或检查网络连接。')
  } finally {
    isLoading.value = false
  }
}

const sendQuickQuestion = (question) => {
  inputMessage.value = question
  sendMessage()
}

const clearHistory = async () => {
  try {
    if (sessionId.value) {
      await axios.delete(`/api/history/${sessionId.value}`)
    }
    messages.value = []
    ElMessage.success('已清空聊天记录')
  } catch (error) {
    console.error('清空历史失败:', error)
    messages.value = []
  }
}

onMounted(() => {
  fetchSystemInfo()
})
</script>

<style scoped>
.chat-bot-container {
  display: flex;
  flex-direction: column;
  height: 100%;
  background: #fff;
  border-radius: 16px;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);
  overflow: hidden;
}

.chat-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 20px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: #fff;
}

.header-info {
  display: flex;
  align-items: center;
  gap: 12px;
}

.bot-avatar {
  background: rgba(255, 255, 255, 0.2);
}

.avatar-icon {
  font-size: 20px;
}

.header-text {
  display: flex;
  flex-direction: column;
}

.bot-name {
  font-weight: 600;
  font-size: 16px;
}

.bot-status {
  font-size: 12px;
  opacity: 0.9;
  display: flex;
  align-items: center;
  gap: 4px;
}

.bot-status::before {
  content: '';
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

.status-online { color: #67c23a; }
.status-simulate { color: #e6a23c; }
.status-offline { color: #909399; }

.header-actions {
  display: flex;
  gap: 8px;
}

.header-actions .el-button {
  color: rgba(255, 255, 255, 0.9);
}

.header-actions .el-button:hover {
  color: #fff;
  background: rgba(255, 255, 255, 0.15);
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  background: #f5f7fa;
}

.welcome-section {
  text-align: center;
  padding: 40px 20px;
}

.welcome-icon {
  font-size: 48px;
  margin-bottom: 16px;
}

.welcome-title {
  font-size: 20px;
  color: #303133;
  margin-bottom: 8px;
}

.welcome-desc {
  color: #909399;
  margin-bottom: 20px;
}

.quick-questions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 10px;
}

.quick-tag {
  cursor: pointer;
  transition: all 0.3s;
}

.quick-tag:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
}

.message-item {
  display: flex;
  gap: 12px;
  margin-bottom: 20px;
}

.message-item.user {
  flex-direction: row-reverse;
}

.message-avatar {
  flex-shrink: 0;
}

.user-avatar {
  margin-left: auto;
}

.message-content-wrapper {
  max-width: 70%;
  min-width: 100px;
}

.message-header {
  margin-bottom: 4px;
}

.sender-name {
  font-size: 12px;
  color: #909399;
}

.message-content {
  background: #fff;
  border-radius: 12px;
  padding: 12px 16px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}

.message-item.user .message-content {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: #fff;
}

.message-text {
  word-break: break-word;
  line-height: 1.6;
}

.typing-indicator {
  display: flex;
  gap: 4px;
  padding: 4px 0;
}

.typing-indicator .dot {
  width: 8px;
  height: 8px;
  background: #667eea;
  border-radius: 50%;
  animation: typing 1.4s infinite;
}

.typing-indicator .dot:nth-child(2) {
  animation-delay: 0.2s;
}

.typing-indicator .dot:nth-child(3) {
  animation-delay: 0.4s;
}

@keyframes typing {
  0%, 60%, 100% {
    transform: translateY(0);
    opacity: 0.4;
  }
  30% {
    transform: translateY(-4px);
    opacity: 1;
  }
}

.response-content {
  white-space: pre-line;
}

.response-text {
  margin-bottom: 12px;
}

.section-title {
  font-size: 12px;
  font-weight: 600;
  color: #606266;
  margin-bottom: 8px;
  padding-top: 8px;
  border-top: 1px solid #ebeef5;
}

.entities-section {
  margin-top: 12px;
}

.entity-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.entity-tag {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.entity-type {
  opacity: 0.8;
}

.entity-source {
  font-size: 11px;
  opacity: 0.6;
}

.graph-section {
  margin-top: 12px;
}

.graph-results {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.graph-result-item {
  background: #f5f7fa;
  border-radius: 8px;
  padding: 10px;
}

.graph-query {
  margin-bottom: 6px;
}

.query-type {
  font-size: 11px;
  color: #909399;
  margin-left: 4px;
}

.graph-data pre {
  margin: 0;
  font-size: 11px;
  background: #fff;
  padding: 8px;
  border-radius: 4px;
  overflow-x: auto;
}

.message-time {
  font-size: 11px;
  color: #c0c4cc;
  margin-top: 6px;
}

.processing-time {
  margin-left: 8px;
  color: #909399;
}

.chat-footer {
  padding: 16px 20px;
  background: #fff;
  border-top: 1px solid #ebeef5;
}

.system-status {
  display: flex;
  gap: 8px;
  margin-bottom: 12px;
}

.input-area {
  display: flex;
  gap: 12px;
  align-items: flex-end;
}

.chat-input {
  flex: 1;
}

.send-button {
  height: auto;
  padding: 12px 24px;
}

.input-hint {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 8px;
  font-size: 12px;
  color: #c0c4cc;
}

.hint-separator {
  color: #e4e7ed;
}

.message-item.user .section-title {
  border-color: rgba(255, 255, 255, 0.2);
  color: rgba(255, 255, 255, 0.8);
}

.message-item.user .message-time {
  color: rgba(255, 255, 255, 0.6);
}
</style>
