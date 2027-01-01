# Kubernetes ML Serving and CI/CD Practices

Containerizing machine learning services with Docker ensures identical Python dependencies, system libraries, and runtime configurations from local laptops to staging and production clusters. Multi-stage Dockerfiles separate build dependencies (compilers and wheels) from slim runtime images, keeping container image sizes smaller and reducing attack surface and cold-start pull times.

On Kubernetes (or local kind clusters used for integration testing), an ML inference service typically deploys as a Deployment resource behind a Service. Resource requests and limits define CPU and memory guarantees so the scheduler avoids bin-packing heavy inference pods onto starved nodes. Two HTTP probes protect availability during startup and live traffic: readinessProbe stops routing traffic until models and vector indexes finish loading into memory, while livenessProbe restarts a pod only when the process becomes deadlocked or unrecoverable.

Horizontal Pod Autoscaling (HPA) adjusts replica counts based on CPU utilization, memory pressure, or custom metrics like request queue depth and p95 latency. For model serving with long model-load times (10 to 60 seconds), setting an appropriate minReadySeconds and conservative scale-down stabilization window prevents thrashing replicas during bursty traffic.

Continuous integration (CI) pipelines built with GitHub Actions validate every pull request before merge. Practical ML CI runs three fast checks: linting and formatting, deterministic unit tests on CPU (data chunking, retrieval fusion, API validation, and schema checks), and a container build smoke test. Heavy GPU benchmarks or full dataset retraining run separately on scheduled workflows or manual dispatch tags rather than blocking every pull request.

Observability completes production serving. Structured JSON logs record request ID, retrieval mode, retry count, and stage latencies (retrieve_ms, generate_ms, verify_ms, total_ms). Exporting p50, p95, and p99 latency histograms alongside error rates and cache hit ratios enables teams to pinpoint whether slow responses originate in embedding generation, reranking, or external LLM calls.
