"""
RAG Pipeline — HyperFoundry-Mini knowledge layer.

Ingests three data sources into ChromaDB:
  1. Scraped plus.ai public pages (real PlusAI tech docs)
  2. PlusScene entries (scene metadata)
  3. RightSeaterLog entries (synthetic right-seater observations)

Answers natural language queries like:
  "How does PlusAI's Guardrails layer work?"
  "What happened in construction zone scenes?"
  "How many interventions were recorded at night?"

This mirrors the ML Engineer intern's exact task:
  "Build an AI Assistant to query company knowledge and test results."
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

PLUSAI_URLS = [
    "https://plus.ai/news-and-insights/2025-08-01-inside-plus-av2-approach-superdrive/",
    "https://plus.ai/technology",
    "https://plus.ai/technology/safety",
    "https://plus.ai/solutions/superdrive",
    "https://plus.ai/solutions/hyperfoundry",
    "https://plus.ai/company",
]

PLUSAI_STATIC_DOCS = [
    {
        "source": "PlusAI AV2.0 Architecture — Reflex",
        "text": (
            "Reflex is PlusAI's end-to-end AI model at the heart of SuperDrive. "
            "It fuses raw sensor data from cameras, lidar, and radar into a 360-degree "
            "Bird's Eye View of the truck's surroundings extending up to 1 km ahead. "
            "Reflex is trained end-to-end on real-world driving data and optimizes the full "
            "sensors-to-steering pipeline as one unified system. "
            "A key design choice is the 'interpretable split' between Perception and "
            "Motion Forecasting inside Reflex, allowing engineers to verify internal reasoning. "
            "Motion forecasting uses three prediction modes: joint prediction (what might happen "
            "next), conditional prediction (if the truck takes an action, how will others respond), "
            "and goal-conditioned prediction (safe feasible paths to destination)."
        ),
    },
    {
        "source": "PlusAI AV2.0 Architecture — Reasoning",
        "text": (
            "The Reasoning layer in SuperDrive comprises a Vision-Language Model (VLM) that "
            "interprets driving scenes like a human would, using both visual and contextual cues. "
            "While Reflex handles real-time driving, Reasoning constantly monitors for unusual "
            "or ambiguous situations and provides high-level guidance when needed. "
            "It acts like a supervising co-driver. Because the VLM is trained on billions of "
            "images and video clips, Reasoning can generalize to new situations through zero-shot "
            "learning — recognizing patterns in construction zones, traffic cops directing traffic, "
            "and other edge cases it has never seen before. "
            "PlusAI integrates NVIDIA's Alpamayo foundation model (10B parameters) and distills "
            "it to a 0.5B edge model for on-board low-latency inference."
        ),
    },
    {
        "source": "PlusAI AV2.0 Architecture — Guardrails",
        "text": (
            "Guardrails is a rule-based safety system that acts as a permanent backstop in SuperDrive. "
            "It constantly monitors the truck's planned trajectory and blocks behavior that would "
            "violate fundamental safety principles: no collisions, safe following distances, "
            "speed compliance, and lane discipline. "
            "If Guardrails determines a proposed trajectory produced by Reflex would result in "
            "unsafe behavior, it rejects it automatically. "
            "In the rare case that no valid options remain, SuperDrive triggers a controlled "
            "minimal-risk stopping maneuver. "
            "Guardrails sits above the AI models as the ultimate arbiter of safety."
        ),
    },
    {
        "source": "PlusAI AV2.0 Architecture — Fallback",
        "text": (
            "The Fallback system in SuperDrive is a fully independent, redundant backup that "
            "continuously monitors the health of the primary driving system. "
            "It has its own dedicated sensor suite and runs on a physically separate computer "
            "with isolated power. Fallback itself is redundant at the hardware level with "
            "independent braking, steering, throttle, and cooling. "
            "If it detects a fault in the primary driving system, Fallback takes over automatically "
            "and guides the truck to a safe stop, preferring highway exits over stopping in live traffic."
        ),
    },
    {
        "source": "PlusAI SuperDrive 6.0 Release — March 2026",
        "text": (
            "SuperDrive 6.0 was released in March 2026 with two major new capabilities: "
            "night driving and construction zone handling. "
            "The release achieved 10x faster AI training through auto-labeling, imitation learning, "
            "and reinforcement learning. "
            "The motion forecasting sub-model achieves a 2x improvement in predicting trajectories "
            "of dynamic actors including merging vehicles, pedestrians, and lane-changing traffic. "
            "The system is built on a distributed compute architecture across multi-node "
            "NVIDIA DRIVE Orin and Thor SoCs. "
            "SuperDrive 6.0 is trained on over 7 million miles of real-world driving across the US, Europe, and Asia."
        ),
    },
    {
        "source": "PlusAI Key Performance Indicators — H2 2025",
        "text": (
            "PlusAI's published Safety KPIs for the second half of 2025: "
            "Safety Case Readiness (SCR) reached 90.1%, up from 86.1% in H1 2025. "
            "Autonomous Miles Percentage (AMP) is 99.2%, up from 98.6% in H1 2025. "
            "Remote Assistance-Free Trips (RAFT) increased to 79.0%, up from 76.2% in H1 2025. "
            "These metrics reflect consistent progress across system maturity, operational efficiency, "
            "and autonomy performance. PlusAI is targeting commercial launch in 2027 for factory-built Level 4 trucks."
        ),
    },
    {
        "source": "PlusAI HyperFoundry Platform",
        "text": (
            "HyperFoundry is PlusAI's AI data and tools platform — the 'AI Factory' used to build SuperDrive. "
            "It contains production-validated sensor data, trained models, and simulation tools "
            "from PlusAI's Level 4 autonomous trucking stack. "
            "HyperFoundry supports third-party autonomous system development across L2+, ADAS, "
            "defense, robotics, and mining use cases. "
            "Internal databases include bagdb (ROS bag files from road tests), "
            "pluscene (scene-level annotations and metadata), and right-seater logs "
            "(human safety driver observations during testing). "
            "PlusAI reported a $25M contracted backlog for HyperFoundry as of April 2026."
        ),
    },
    {
        "source": "PlusAI Sensor Stack",
        "text": (
            "PlusAI's SuperDrive sensor suite provides 360-degree awareness around the truck. "
            "It includes a combination of cameras (multiple views), LiDAR units, and radar, "
            "all positioned around the tractor for a high-fidelity environment model. "
            "The sensor range extends up to a full kilometer ahead in favorable conditions. "
            "The system maintains performance under sensor degradation, calibration drift, "
            "and partial hardware failures — conditions that distinguish a demonstration system "
            "from a commercially deployable product. "
            "Hardware compute runs on NVIDIA DRIVE AGX Thor SoC powered by Blackwell architecture."
        ),
    },
]


class RAGPipeline:
    """
    RAG Pipeline for AutonomyVision.

    Knowledge sources:
      - Static PlusAI architecture documents (above)
      - Web-scraped plus.ai pages (on demand)
      - PlusScene scene metadata
      - RightSeaterLog synthetic observations

    Usage:
        rag = RAGPipeline(persist_dir='./data/chroma')
        rag.ingest_pluscene(ps)
        rag.ingest_right_seater(rsl)
        answer = rag.query("How does Guardrails work?")
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self._db = None
        self._ready = False
        self._n_docs = 0
        self._init_db()

    def _init_db(self) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.PersistentClient(path=str(self.persist_dir))
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.embedding_model_name
            )
            self._db = client.get_or_create_collection(
                name="autonomyvision_kb",
                embedding_function=ef,
            )
            # Always ingest static PlusAI docs
            self._ingest_static_docs()
            self._ready = True
            print(f"[RAG] ChromaDB ready. Collection has {self._db.count()} documents.")
        except ImportError:
            print("[RAG] chromadb not installed. Run: pip install chromadb sentence-transformers")
        except Exception as e:
            print(f"[RAG] Init error: {e}")

    def _ingest_static_docs(self) -> None:
        """Ingest the static PlusAI architecture documents."""
        existing_ids = set(self._db.get()["ids"]) if self._db.count() > 0 else set()
        docs, ids, metas = [], [], []
        for i, doc in enumerate(PLUSAI_STATIC_DOCS):
            doc_id = f"plusai_static_{i}"
            if doc_id not in existing_ids:
                docs.append(doc["text"])
                ids.append(doc_id)
                metas.append({"source": doc["source"], "type": "plusai_architecture"})
        if docs:
            self._db.add(documents=docs, ids=ids, metadatas=metas)
            print(f"[RAG] Ingested {len(docs)} PlusAI architecture documents.")

    def scrape_and_ingest_plusai_web(self) -> int:
        """
        Scrape plus.ai public pages and add to knowledge base.
        Call this once to enrich the RAG with live web content.
        """
        try:
            import requests
            from bs4 import BeautifulSoup
        except ImportError:
            print("[RAG] requests / beautifulsoup4 not installed.")
            return 0

        ingested = 0
        existing_ids = set(self._db.get()["ids"]) if self._db.count() > 0 else set()

        for url in PLUSAI_URLS:
            doc_id = f"web_{url.replace('/', '_').replace(':', '')[-40:]}"
            if doc_id in existing_ids:
                continue
            try:
                resp = requests.get(url, timeout=10)
                soup = BeautifulSoup(resp.text, "html.parser")
                # Extract main text content
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                text = " ".join(soup.get_text(separator=" ").split())
                if len(text) > 200:
                    # Chunk into ~500 word segments
                    words = text.split()
                    for j in range(0, len(words), 500):
                        chunk = " ".join(words[j: j + 500])
                        chunk_id = f"{doc_id}_chunk{j//500}"
                        if chunk_id not in existing_ids:
                            self._db.add(
                                documents=[chunk],
                                ids=[chunk_id],
                                metadatas=[{"source": url, "type": "web_scraped"}],
                            )
                            ingested += 1
                time.sleep(0.5)  # polite crawl rate
            except Exception as e:
                print(f"[RAG] Failed to scrape {url}: {e}")

        print(f"[RAG] Web scraping complete. Ingested {ingested} chunks.")
        return ingested

    def ingest_pluscene(self, pluscene) -> int:
        """Add PlusScene scene entries to the knowledge base."""
        if not self._db:
            return 0
        docs = pluscene.to_rag_documents()
        existing_ids = set(self._db.get()["ids"]) if self._db.count() > 0 else set()
        new_docs, new_ids, new_metas = [], [], []
        for i, doc in enumerate(docs):
            doc_id = f"pluscene_{i}"
            if doc_id not in existing_ids:
                new_docs.append(doc)
                new_ids.append(doc_id)
                new_metas.append({"source": "pluscene", "type": "scene_metadata"})
        if new_docs:
            self._db.add(documents=new_docs, ids=new_ids, metadatas=new_metas)
            print(f"[RAG] Ingested {len(new_docs)} PlusScene entries.")
        return len(new_docs)

    def ingest_right_seater(self, rsl) -> int:
        """Add right-seater log entries to the knowledge base."""
        if not self._db:
            return 0
        docs = rsl.to_rag_documents()
        existing_ids = set(self._db.get()["ids"]) if self._db.count() > 0 else set()
        new_docs, new_ids, new_metas = [], [], []
        for i, doc in enumerate(docs):
            doc_id = f"rightseater_{i}"
            if doc_id not in existing_ids:
                new_docs.append(doc)
                new_ids.append(doc_id)
                new_metas.append({"source": "right_seater_logs", "type": "operator_log"})
        if new_docs:
            self._db.add(documents=new_docs, ids=new_ids, metadatas=new_metas)
            print(f"[RAG] Ingested {len(new_docs)} right-seater log entries.")
        return len(new_docs)

    def query(self, question: str, n_results: int = 5) -> str:
        """
        Query the knowledge base and return a synthesised answer.
        Uses simple retrieval + context assembly.
        For a full LLM answer, pipe context into Qwen/LLaMA.
        """
        if not self._db:
            return "RAG pipeline not initialised."

        results = self._db.query(
            query_texts=[question],
            n_results=min(n_results, self._db.count()),
        )
        if not results["documents"] or not results["documents"][0]:
            return "No relevant documents found in the knowledge base."

        docs = results["documents"][0]
        metas = results["metadatas"][0]

        # Assemble context
        context_parts = []
        for doc, meta in zip(docs, metas):
            source = meta.get("source", "unknown")
            context_parts.append(f"[Source: {source}]\n{doc}")
        context = "\n\n---\n\n".join(context_parts)

        # Return context (in production, pipe this into Qwen/LLaMA for generation)
        return (
            f"Based on {len(docs)} retrieved documents from the AutonomyVision knowledge base "
            f"(sources: PlusAI architecture docs, pluscene metadata, right-seater logs):\n\n"
            f"{context}"
        )

    def is_ready(self) -> bool:
        return self._ready and self._db is not None

    def stats(self) -> dict:
        if not self._db:
            return {"status": "not_initialised"}
        return {
            "status": "ready",
            "total_documents": self._db.count(),
            "embedding_model": self.embedding_model_name,
            "persist_dir": str(self.persist_dir),
        }
