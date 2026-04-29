<template>
  <div class="app-container">
    <header class="app-header">
      <div class="header-content">
        <h1 class="app-title">
          <span class="title-icon">🏥</span>
          医疗知识图谱问答系统
        </h1>
        <p class="app-subtitle">基于知识图谱与深度学习的智能医疗助手</p>
      </div>
    </header>
    
    <main class="app-main">
      <div class="chat-wrapper">
        <ChatBot />
      </div>
    </main>
    
    <footer class="app-footer">
      <p class="footer-text">
        ⚠️ 提示：本系统仅供参考，如有不适请及时就医
      </p>
    </footer>
  </div>
</template>

<script setup>
import ChatBot from './components/ChatBot.vue'
</script>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  min-height: 100vh;
}

.app-container {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

.app-header {
  background: rgba(255, 255, 255, 0.95);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid rgba(0, 0, 0, 0.05);
  padding: 20px 0;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.header-content {
  max-width: 900px;
  margin: 0 auto;
  padding: 0 20px;
  text-align: center;
}

.app-title {
  font-size: 28px;
  font-weight: 700;
  color: #303133;
  margin-bottom: 8px;
}

.title-icon {
  margin-right: 12px;
}

.app-subtitle {
  font-size: 14px;
  color: #909399;
}

.app-main {
  flex: 1;
  padding: 20px;
  display: flex;
  justify-content: center;
  align-items: center;
}

.chat-wrapper {
  width: 100%;
  max-width: 900px;
  height: calc(100vh - 200px);
  min-height: 500px;
}

.app-footer {
  background: rgba(255, 255, 255, 0.9);
  padding: 15px 0;
  text-align: center;
  border-top: 1px solid rgba(0, 0, 0, 0.05);
}

.footer-text {
  font-size: 12px;
  color: #909399;
}
</style>
