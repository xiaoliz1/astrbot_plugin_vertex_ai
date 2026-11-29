# AstrBot Google Vertex AI Plugin

参照 [astrbot_plugin_chatgpt_codex](https://github.com/xiaoliz1/astrbot_plugin_chatgpt_codex) 架构设计的 **Google Cloud Vertex AI 原生 Provider 插件**，用于在 AstrBot 中直接接入 Vertex AI 上的 Gemini 模型。

## ✨ 核心特性

- **原生 AstrBot Provider (`vertex_ai`)**：自动注册 `Google Vertex AI` 模型提供商，直接在 AstrBot WebUI 中切换为默认对话模型。
- **支持 3 种 Vertex AI 鉴权方式**：
  1. `express_api_key`：**Vertex AI API Key / Express Mode**（无需配置 Project ID 和 Location，粘贴 Key 即可使用）；
  2. `service_account`：**GCP 服务账号 JSON 密钥**（支持本地文件路径或直接内联粘贴 JSON，适合 Docker 部署）；
  3. `adc`：**Application Default Credentials**（自动读取 `GOOGLE_APPLICATION_CREDENTIALS`、`gcloud` 或 GCE/Cloud Run Metadata）。
- **原生流式输出（SSE）与重试**：基于 `httpx` 直连 Vertex AI REST/SSE 端点，支持 `429/5xx` 指数退避重试与代理配置。
- **AstrBot 工具调用桥接 + Thought Signature 保留**：完整转换 AstrBot `ToolSet` 为 Vertex AI `functionDeclarations`，自动清洗不兼容的 JSON Schema 字段，并在多轮工具调用中保留 Gemini 的 `thoughtSignature`。
- **多模态输入**：支持文本、图片（Base64 / 本地文件 / URL / `gs://`）、音频以及 AstrBot 引用/附件安全降级。
- **思考模式与联网搜索**：支持 Gemini 2.5 `thinkingBudget` 与 Gemini 3+ `thinkingLevel`（默认隐藏内部思维链不泄漏到群聊），并可选开启 Vertex AI 原生 Google Search Grounding。
- **本地 SQLite Usage 统计 & WebUI 面板**：记录服务端真实返回的 `usageMetadata`（含缓存命中与思考 Token），提供概览页、设置页和 `/vertex` 管理命令。
- **敏感信息自动脱敏**：错误消息与日志自动遮蔽 API Key、Bearer Token 与服务账号私钥。

---

## 🚀 安装与接入 AstrBot

### 1. 复制插件到 AstrBot 插件目录

将本目录放入 AstrBot 的 `data/plugins/` 下：

```text
AstrBot/data/plugins/astrbot_plugin_vertex_ai
```

### 2. 安装依赖并重启 AstrBot

AstrBot 启动时通常会自动安装 `requirements.txt` 中的依赖；如未自动安装，可在 AstrBot 所在 Python 环境手动执行：

```bash
pip install -r requirements.txt
```

重启 AstrBot 后，插件会自动在模型提供商列表中注册 **Google Vertex AI (`vertex_ai`)**。

### 3. 配置 Vertex AI 凭据

在 AstrBot WebUI 的 **插件管理 → Google Vertex AI → 设置**（或插件自带 WebUI 设置页）中选择一种鉴权方式：

#### 方式 A：Vertex AI API Key / Express Mode（最简单）
- `auth_mode`: `express_api_key`
- `api_key`: 填入你的 **Vertex AI API Key**（注意：不能使用 Google AI Studio 的 Key）
- `default_model`: 例如 `gemini-2.5-flash`

#### 方式 B：GCP Service Account JSON（推荐生产/企业环境）
- `auth_mode`: `service_account`
- `project_id`: 你的 GCP Project ID（留空时会自动从 JSON 读取）
- `location`: 推荐 `global`（也可用 `us-central1`、`asia-northeast1` 等）
- `service_account_json_path`: 服务账号密钥文件绝对路径（或直接粘贴到 `service_account_json_inline`）
- 确保该服务账号已授予 **Vertex AI User (`roles/aiplatform.user`)** 角色，且项目已启用 **Vertex AI API (`aiplatform.googleapis.com`)**。

#### 方式 C：ADC（云主机 / gcloud 环境）
- `auth_mode`: `adc`
- `project_id`: 你的 GCP Project ID
- `location`: `global` 或指定区域

### 4. 在 AstrBot 中启用

1. 进入 AstrBot WebUI → **服务提供商** → 找到 **Google Vertex AI (`vertex_ai`)** → 勾选启用并设为当前对话模型；
2. 在聊天中发送 `/vertex test`（或在插件概览页点击「测试连接」）验证连通性。

---

## 💬 管理命令

```text
/vertex status                      # 查看当前鉴权状态、默认模型与今日用量
/vertex test                        # [管理员] 发送最小测试请求验证连通性
/vertex models                      # 查看内置与当前已注册模型列表
/vertex model <model_id>            # [管理员] 切换默认模型（支持自定义新模型 ID）
/vertex thinking <auto|off|low|medium|high>  # [管理员] 调整思考模式强度
/vertex usage [today|7d|30d|reset]  # 查看本地 Token 统计（reset 仅管理员可用）
```

---

## 🧪 运行单元测试

```bash
python -m unittest discover -s tests -v
```
