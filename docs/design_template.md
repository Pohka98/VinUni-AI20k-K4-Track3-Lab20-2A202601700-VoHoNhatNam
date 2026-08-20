# Design Doc: Multi-Agent Research System

## Problem

Trả lời một câu hỏi nghiên cứu dài (vd. "Compare single-agent and multi-agent architectures for
research tasks") bằng cách: tìm nguồn thông tin liên quan, tổng hợp thành ghi chú có trích dẫn,
phân tích và đối chiếu các luận điểm, sau đó viết một câu trả lời hoàn chỉnh cho audience kỹ
thuật — kèm kiểm tra chất lượng trích dẫn trước khi trả kết quả.

## Why multi-agent?

Một agent đơn (baseline) phải tìm nguồn, tổng hợp, phân tích, và viết trong **một** lệnh gọi LLM
duy nhất. Điều này che giấu lỗi: nếu bước tìm nguồn kém, ta không biết vì mọi thứ trộn vào một
completion. Multi-agent tách các bước có nhu cầu thông tin/kiểm chứng khác nhau:

- Researcher cần *recall* (tìm đủ nguồn liên quan).
- Analyst cần *đối chiếu* (so sánh, phát hiện mâu thuẫn/bằng chứng yếu) — một việc khác hẳn với
  việc viết văn xuôi.
- Writer cần *precision trong diễn đạt* cho đúng audience.
- Critic (bonus) kiểm tra độc lập, không dùng lại context đã "thuyết phục" Writer.

Đánh đổi: multi-agent tốn nhiều iteration/latency hơn baseline (xem `reports/benchmark_report.md`).
Nó chỉ đáng giá khi decomposition tạo ra thông tin/kiểm chứng thực sự khác biệt — nếu không,
overhead điều phối sẽ xóa sạch lợi ích chất lượng (đây cũng chính là câu hỏi nghiên cứu của corpus
offline, topic 01).

## Agent roles

| Agent | Responsibility | Input | Output | Failure mode |
|---|---|---|---|---|
| Supervisor | Route tới worker tiếp theo hoặc dừng | `ResearchState` hiện tại | `next_route` + `route_history` | Route sai / loop vô hạn → chặn bằng `max_iterations` + bounded retry |
| Researcher | Tìm nguồn, viết research notes có trích dẫn `[source_id]` | `request.query` | `sources`, `research_notes` | Không tìm được nguồn (vd. câu hỏi ngoài phạm vi corpus offline) → `AgentExecutionError`, ghi vào `state.errors` |
| Analyst | Rút luận điểm chính, so sánh quan điểm, gắn cờ bằng chứng yếu | `research_notes` | `analysis_notes` | Chạy khi chưa có `research_notes` → lỗi tường minh ngay, không âm thầm bịa |
| Writer | Viết câu trả lời cuối, giữ trích dẫn | `research_notes` + `analysis_notes` | `final_answer` | Thiếu input bắt buộc → lỗi tường minh; LLM lỗi provider → retry có backoff |
| Critic (bonus) | Kiểm tra độ phủ trích dẫn và citation id lạ trong `final_answer` | `final_answer`, `sources` | `critique_notes` | Không có final_answer → ghi nhận và không chặn workflow |

## Shared state

`core/state.py::ResearchState` — mọi field đều phục vụ debug/handoff:

- `route_history` / `iteration` / `next_route`: để trace được supervisor đã quyết định gì, và
  enforce guardrail max-iterations.
- `sources`: bằng chứng thô, cần cho Analyst đối chiếu và Critic kiểm tra citation id hợp lệ.
- `research_notes` / `analysis_notes` / `final_answer` / `critique_notes`: handoff giữa các
  agent — mỗi agent chỉ đọc field của agent trước, không đọc field tương lai.
- `agent_results`: lịch sử output + metadata (token, cost) của từng agent, dùng cho benchmark.
- `trace`: span có tên + thời lượng + attributes cho từng bước, xuất ra JSON qua
  `observability/tracing.py::export_trace_json`.
- `errors`: lý do fail của từng stage, dùng để Supervisor quyết định retry hay fallback.

## Routing policy

```text
supervisor
   |
   |-- iteration >= max_iterations ------------------------> done
   |-- thiếu sources/research_notes
   |     |-- đã fail researcher >= 2 lần -------------------> done (fallback)
   |     `-- else ------------------------------------------> researcher --\
   |-- thiếu analysis_notes                                                |
   |     |-- đã fail analyst >= 2 lần ----------------------> done         |
   |     `-- else ------------------------------------------> analyst  ----|
   |-- thiếu final_answer                                                  |
   |     |-- đã fail writer >= 2 lần -----------------------> done         |
   |     `-- else ------------------------------------------> writer   ----|
   |-- chưa có critique_notes ---------------------------------> critic ---|
   `-- else ----------------------------------------------------> done     |
                                                                            |
   researcher / analyst / writer / critic mỗi bước chạy xong  <-----------/
   đều quay lại supervisor (LangGraph edge), supervisor đánh giá lại state.
```

Cài đặt cụ thể trong `agents/supervisor.py` (`SupervisorAgent.run`) và graph trong
`graph/workflow.py` (LangGraph `StateGraph(ResearchState)`, conditional edge đọc
`state.next_route`).

## Guardrails

- **Max iterations**: `Settings.max_iterations` (mặc định 6, từ `.env`/`configs/lab_default.yaml`)
  — supervisor ép `done` khi chạm ngưỡng, tránh loop vô hạn.
- **Timeout**: `Settings.timeout_seconds` truyền vào `OpenAI(timeout=...)` và Tavily HTTP call.
- **Retry**: `LLMClient._complete_openai` dùng `tenacity` retry (3 lần, exponential backoff) cho
  lỗi provider tạm thời (`APIError`, `APITimeoutError`).
- **Fallback**: (1) không có `OPENAI_API_KEY`/`TAVILY_API_KEY` → tự động fallback sang offline
  extractive LLM + offline corpus search, không crash. (2) một stage fail liên tiếp
  `MAX_RETRIES_PER_STAGE=2` lần → supervisor route `done` thay vì retry vô hạn.
- **Validation**: `ResearchQuery` (Pydantic, `min_length=5`) chặn input rỗng/quá ngắn ở CLI trước
  khi vào workflow; `CriticAgent` validate citation coverage và citation id hợp lệ sau khi Writer
  chạy xong.

## Benchmark plan

Chạy qua `malab benchmark` (`configs/lab_default.yaml::benchmark.queries`), so sánh baseline vs
multi-agent trên 3 query:

| Query | Metric đo | Kỳ vọng |
|---|---|---|
| "Research GraphRAG state-of-the-art..." | failure_rate | Cả hai variant fail có kiểm soát (query ngoài phạm vi corpus offline) — kiểm tra guardrail không crash, mà trả lỗi rõ ràng |
| "Compare single-agent and multi-agent workflows for customer support" | latency, citation_coverage | Multi-agent chậm hơn baseline nhưng (khi dùng LLM thật) citation_coverage cao hơn nhờ Analyst/Critic |
| "Summarize production guardrails for LLM agents" | quality_score, cost | So sánh cost/quality trade-off giữa 1 lệnh gọi LLM (baseline) và 3-4 lệnh gọi (multi-agent) |

Kết quả thực tế: xem `reports/benchmark_report.md` (sinh tự động, có thể chạy lại bằng
`malab benchmark`). Với offline provider (không có API key), quality/citation-coverage thấp vì
extractive fallback không thực sự "viết" — đây là giới hạn có chủ đích của chế độ offline, không
phải bug của routing/guardrail logic.
