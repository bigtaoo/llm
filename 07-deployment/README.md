# 阶段 7：部署与应用（大纲）

**目标**：把模型变成一个能用、能扛压力的服务，并在上面搭应用。
**预计**：2–3 周 · **硬件**：本机（llama.cpp / Ollama / OpenVINO）+ 按小时租 GPU（vLLM）

## 路线
1. **本地部署**：Ollama、llama.cpp（Vulkan / SYCL 后端可用 Intel 核显）、OpenVINO。
2. **服务端推理引擎**：vLLM（PagedAttention、连续批处理）、SGLang、TensorRT-LLM。OpenAI 兼容 API。
3. **性能指标与压测**：TTFT、TPOT、吞吐量、并发；批大小与延迟的取舍。
4. **应用层**：
   - RAG：切块、嵌入、检索、重排
   - 工具调用与 Agent：函数调用、MCP
   - 评测（eval）：怎样判断你的应用变好了还是变坏了
5. **生产问题**：成本估算、缓存（prefix caching）、安全与提示注入。

## 你会写出
- 本机用 Ollama / llama.cpp 跑起阶段 4 或阶段 6 的模型
- 租一张 GPU，用 vLLM 部署并压测，画"并发 vs 吞吐 / 延迟"曲线
- 一个小 RAG 应用 + 一个带工具调用的 Agent + 一套简单的 eval

## 检查点
- PagedAttention 解决了什么问题？
- 连续批处理（continuous batching）为什么能大幅提高吞吐？
- RAG 效果不好时，按什么顺序排查？

## 资源
- vLLM、SGLang、llama.cpp、Ollama 官方文档
- 论文：*Efficient Memory Management for LLM Serving with PagedAttention*
