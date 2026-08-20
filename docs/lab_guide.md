# Lab Guide: Multi-Agent Research System

## Scenario

Bạn cần xây dựng một research assistant có thể nhận câu hỏi dài, tìm thông tin, phân tích và viết câu trả lời cuối cùng. Lab yêu cầu so sánh hai cách làm:

1. **Single-agent baseline**: một agent làm toàn bộ.
2. **Multi-agent workflow**: Supervisor điều phối Researcher, Analyst, Writer.

## Quy tắc quan trọng

- Không thêm agent nếu không có lý do rõ ràng.
- Mỗi agent phải có responsibility riêng.
- Shared state phải đủ rõ để debug.
- Phải có trace hoặc log cho từng bước.
- Phải benchmark, không chỉ nhìn output bằng cảm tính.

## Milestone 1: Baseline

File gợi ý:

- `src/multi_agent_research_lab/cli.py`
- `src/multi_agent_research_lab/services/llm_client.py`

TODO(student): thay baseline placeholder bằng một call LLM thật.

## Milestone 2: Supervisor

File gợi ý:

- `src/multi_agent_research_lab/agents/supervisor.py`
- `src/multi_agent_research_lab/graph/workflow.py`

TODO(student): implement routing policy.

Gợi ý câu hỏi thiết kế:

- Khi nào gọi Researcher?
- Khi nào gọi Analyst?
- Khi nào gọi Writer?
- Khi nào stop?
- Nếu agent fail thì retry hay fallback?

## Milestone 3: Worker agents

File gợi ý:

- `src/multi_agent_research_lab/agents/researcher.py`
- `src/multi_agent_research_lab/agents/analyst.py`
- `src/multi_agent_research_lab/agents/writer.py`

TODO(student): implement từng worker.

## Milestone 4: Trace và benchmark

File gợi ý:

- `src/multi_agent_research_lab/observability/tracing.py`
- `src/multi_agent_research_lab/evaluation/benchmark.py`
- `src/multi_agent_research_lab/evaluation/report.py`

Benchmark tối thiểu:

| Metric | Cách đo gợi ý |
|---|---|
| Latency | wall-clock time |
| Cost | token usage hoặc provider usage |
| Quality | rubric 0-10 do peer review |
| Citation coverage | số claims có source / tổng claims chính |
| Failure rate | số query fail / tổng query |

## Troubleshooting

### macOS: lỗi SSL certificate khi gọi API qua HTTPS (Tavily, OpenAI, ...)

Triệu chứng: khi implement `SearchClient` (hoặc bất kỳ HTTPS call nào) trên macOS, bạn có thể gặp lỗi kiểu:

```
ssl.SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed:
unable to get local issuer certificate
```

Nguyên nhân: Python cài từ python.org trên macOS **không dùng** certificate store của hệ điều hành, nên không tìm thấy CA bundle hợp lệ. Đây là lỗi môi trường, **không phải** do API key sai.

Cách khắc phục (chọn 1 trong 3):

1. **Chạy script cài certificate đi kèm Python** (nhanh nhất):

   ```bash
   /Applications/Python\ 3.12/Install\ Certificates.command
   ```

   (thay `3.12` bằng version Python của bạn)

2. **Dùng `certifi` trong code** — thêm `certifi` vào dependencies, rồi tạo SSL context khi gọi HTTPS:

   ```python
   import certifi
   import ssl
   from urllib.request import urlopen

   ssl_context = ssl.create_default_context(cafile=certifi.where())
   urlopen(request, timeout=timeout, context=ssl_context)
   ```

3. **Set biến môi trường** trỏ tới CA bundle của certifi (không cần đổi code):

   ```bash
   export SSL_CERT_FILE=$(python -m certifi)
   ```

## Exit ticket

Mỗi nhóm trả lời 2 câu:

1. **Case nào nên dùng multi-agent? Vì sao?**

   Các câu hỏi nghiên cứu dài, cần tổng hợp nhiều nguồn có khả năng mâu thuẫn nhau, và câu trả
   lời sai có chi phí cao (báo cáo kỹ thuật, due diligence, phân tích thị trường). Lý do:
   decomposition tạo ra nhu cầu thông tin/kiểm chứng thực sự khác nhau — Researcher cần recall
   rộng, Analyst cần đối chiếu độc lập, Critic cần kiểm tra không bị "thuyết phục" bởi context
   đã dùng để viết. Trong benchmark của lab (xem `reports/benchmark_report.md`), multi-agent chỉ
   đáng chi phí thêm latency/cost khi nó thực sự nâng citation coverage hoặc bắt được lỗi mà
   baseline bỏ sót — đúng như topic 01 của corpus offline đặt vấn đề.

2. **Case nào không nên dùng multi-agent? Vì sao?**

   Câu hỏi ngắn, có câu trả lời rõ ràng, ít cần đối chiếu nguồn (FAQ, tra cứu 1 fact, viết lại
   văn bản). Multi-agent thêm 3-4 lệnh gọi LLM và nhiều round-trip supervisor mà không tạo thêm
   giá trị — chỉ tăng latency và cost tuyến tính mà không tăng quality. Baseline một agent là đủ
   và benchmark của lab cho thấy rõ: khi Researcher không tìm được nguồn liên quan (case
   "GraphRAG" ngoài phạm vi corpus offline), cả hai kiến trúc đều fail như nhau — multi-agent
   không "cứu" được một pipeline thiếu dữ liệu đầu vào tốt, nó chỉ thêm overhead điều phối.

## Failure mode quan sát được và cách fix

**Failure mode**: khi câu hỏi nằm ngoài phạm vi corpus offline (vd. "GraphRAG" — corpus chỉ chứa
kiến thức về kiến trúc multi-agent, không có GraphRAG), `SearchClient._search_offline_corpus`
không tìm được document nào overlap với query tokens. `ResearcherAgent` raise
`AgentExecutionError`, `Supervisor` retry researcher một lần nữa (vẫn fail vì corpus không đổi),
rồi sau `MAX_RETRIES_PER_STAGE=2` lần fail thì route `done` — workflow dừng có kiểm soát với
`final_answer=None` và `state.errors` ghi rõ lý do, thay vì crash hoặc lặp vô hạn.

**Cách fix / cải thiện**: retry một truy vấn giống hệt nhau không giúp ích khi nguyên nhân là
*thiếu dữ liệu*, không phải lỗi tạm thời — nên bounded-retry chỉ hợp lý cho lỗi network/provider
(đã áp dụng qua `tenacity` trong `LLMClient`), không hợp lý cho "no sources found". Cải thiện khả
thi: (1) khi retry researcher, đổi search strategy (vd. mở rộng bằng cách bỏ bớt token lọc, hoặc
thử `Tavily` thật nếu có key) thay vì gọi lại y hệt; (2) khi supervisor route `done` vì fail liên
tục, để `WriterAgent` chạy một pass "graceful degradation" trả lời rằng hệ thống không tìm được
nguồn đáng tin cậy, thay vì trả `final_answer=None` hoàn toàn — tốt hơn cho UX dù chất lượng thấp
hơn một câu trả lời có nguồn.
