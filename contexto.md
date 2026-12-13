# contexto.md — Footnote (5º proyecto de portafolio)

Última actualización: 13 dic 2026.

## Qué es
RAG agéntico sobre reportes financieros de la SEC (10-K, 10-Q, 8-K, earnings) con el **harness de evaluación como pieza central**: cada respuesta cita la página exacta y cada parte del pipeline se mide contra evidencia real (página de oro) de FinanceBench, con intervalos de confianza y un gate de CI.

## Por qué este tema
Análisis de vacantes de AI engineer 2026: evaluación de IA 56%, agentes 50%, RAG 26–40%, monitoreo 31% (KDnuggets; análisis de 3,449 vacantes en dev.to). Los otros proyectos de Amo ya cubren grafos/fraude (Sentinel), causalidad (Lever) y blockchain (Quantum Canary); ninguno cubría RAG sobre documentos ni evals de LLM.

## Datos
- FinanceBench (Patronus AI), split open-source: 150 preguntas, 360 filings, 53,399 páginas. Licencia CC BY-NC 4.0; se descarga en tiempo de ejecución desde raw.githubusercontent.com (no se redistribuye).
- `evidence_page_num` es 0-indexado y coincide con PyMuPDF (verificado: 189/189 evidencias).

## Estado (v0.1)
| Parte | Estado |
|---|---|
| Ingesta PDF con reconstrucción de filas de tabla | Hecho |
| Router (empresa/año/trimestre/tipo) | Hecho: empresa 98%, filing correcto top-1 85%, top-2 91% |
| Retrieval BM25 / TF-IDF / LSA / denso enchufable / RRF / prior numérico | Hecho |
| Ablación real (reports/retrieval_ablation.md) | Hecho: Hit@5 0.19 → 0.59 (IC 0.51–0.67); sin router cae a 0.09 |
| Agente con herramientas + single-shot RAG | Código + tests con LLM simulado |
| Scoring (numérico determinista, juez LLM, citas, abstención) | Hecho |
| Trazas OpenTelemetry GenAI (JSONL + OTLP opcional) | Hecho |
| Gate de CI (GitHub Actions) | Hecho, pasa en local |
| App Streamlit (retrieval sin LLM, replay, live, evals, trazas) | Hecho, probada en navegador headless |
| Tests | 15 pasando, ruff limpio |

## Pendiente (lo que necesita a Amo o un LLM real)
1. Crear el repo vacío en GitHub (nombre sugerido: `footnote-financial-rag`) y empujar el bundle.
2. Correr las evals de respuesta con un LLM real (desde la nube no hay acceso a modelos): `ollama pull qwen3:8b` y `FOOTNOTE_PROVIDER=ollama footnote eval --answerer agent --judge` y luego `--answerer single`. Commitear `runs/*.jsonl`, `runs/llm_cache.json` y `reports/answers_*.json`, y pegar la tabla agente vs single-shot en el README.
3. Agregar embeddings neuronales (bge-m3 o Qwen3-Embedding vía Ollama) en `DenseRetriever` y una fila en la ablación.
4. Desplegar la app en Streamlit Community Cloud (entry point `app/streamlit_app.py`; en la nube usa el corpus de 84 filings con `FOOTNOTE_DEMO_SMALL=1` si la memoria no alcanza).
5. Validar en un segundo benchmark (FinQA/DocFinQA) porque el léxico de expansión se ajustó viendo fallos de estas mismas 150 preguntas (dicho en el README).

## Decisiones
- Sin LangGraph aquí a propósito: loop de herramientas propio y transparente (Sentinel ya muestra LangGraph).
- Todo gratis: sin APIs de pago; proveedor de LLM intercambiable (Ollama, Groq, OpenRouter, Gemini) con modo replay.
- Commits con autor JalilSynth, sin Co-Authored-By de Claude.

## Cómo correr
```
pip install -e ".[dev,app]"
footnote download && footnote ingest
footnote ablation
streamlit run app/streamlit_app.py
pytest -q
```
