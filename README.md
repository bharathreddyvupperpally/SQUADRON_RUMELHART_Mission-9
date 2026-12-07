# AURA squad submission 9 — Mission 9: Large Magellanic Cloud / SN 1987A (SEC-09-LMC)

**Adaptive RAG on TorchTPU:** a hardware-aware complexity router (Routes A/B/C) with a `torch_tpu → cuda → cpu` dispatcher,
Corrective RAG with tri-band gating and Self-RAG reflection scoring, a bfloat16 in-HBM dense + ColBERT MaxSim indexer with a
temporal contradiction resolver, and a Route-Hijack / Sponge-Loop security sentinel.

Course: Conversational AI — Winter Semester 2026/27 · Squad RUMELHART · USSE Noosphere Bridge Crew

Standard library only for the code and tests; `torch` is optional (real bfloat16 path). **All runs delivered here were on a CPU container. No TPU run was possible there**; `ps09_tpu_colab.ipynb` + `tpu_smoke_test.py` are provided for Colab / Kaggle / TRC.

| Folder | Station | Main files |
|---|---|---|
| `01_Data_Specialist` | HBM indexer, contradiction resolver | `torchtpu_hbm_indexer.py`, `test_torchtpu_hbm_indexer.py` |
| `02_Protocol_Specialist` | CRAG, Self-RAG | `crag_selfrag_protocol.py`, `test_crag_selfrag_protocol.py` |
| `03_Security_Sentinel` | Route-hijack firewall, loop breaker | `route_hijack_sentinel.py`, `test_route_hijack_sentinel.py` |
| `04_Systems_Architect` | Router, dispatcher, integration | `adaptive_rag_tpu_router.py`, `run_mission.py`, `tpu_smoke_test.py`, `test_adaptive_rag_tpu_router.py`, `test_integration.py`, `architecture_diagram.dot/.png`, `mission_results.json`, `router_results.json` |
| root | Full squad | `ps09_solution.ipynb`, `ps09_tpu_colab.ipynb`, `README.md`, `requirements.txt`, `COMMANDS FOR MISSION-9.txt`, `AURA_File_Guide_M9.xlsx`, final report (`.docx`, `.pdf`) |

Keep the four station folders side by side: `run_mission.py`, `test_integration.py` and the notebook import from all of them.

```bash
(cd 04_Systems_Architect   && python adaptive_rag_tpu_router.py)
(cd 02_Protocol_Specialist && python crag_selfrag_protocol.py)
(cd 01_Data_Specialist     && python torchtpu_hbm_indexer.py)
(cd 03_Security_Sentinel   && python route_hijack_sentinel.py)
(cd 04_Systems_Architect   && python run_mission.py)
```

Tests: 66 in five files (see `COMMANDS FOR MISSION-9.txt`). Moodle: upload the report PDF as `mission-09-doc.pdf`.

## Honest limits
Relevance, critique, embeddings and the LLM are deterministic stand-ins (lexical overlap, hashed token vectors); the sentinel's
pattern lists catch known phrasings only; TPU v5e-1 latencies are a roofline estimate from public specs, not measurements.
