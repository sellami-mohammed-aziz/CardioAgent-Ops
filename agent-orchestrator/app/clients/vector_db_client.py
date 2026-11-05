import logging
from typing import Optional, List, Dict, Any
import httpx
from app.config import settings

logger = logging.getLogger("agent-orchestrator.vector_db_client")


class VectorDBClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or settings.vector_db_url).rstrip("/")

    async def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Searches vector-db microservice for medical ESC guidelines documents."""
        if settings.mock_mode:
            return self._mock_search(query, top_k)

        try:
            async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/search",
                    json={"query": query, "top_k": top_k}
                )
                response.raise_for_status()
                data = response.json()
                if "documents" in data:
                    return data["documents"]
                elif isinstance(data, list):
                    return data
                return [{"content": str(data), "score": 1.0}]
        except (httpx.HTTPError, Exception) as exc:
            logger.warning(f"vector-db connection failed ({exc}). Falling back to mock guidelines.")
            return self._mock_search(query, top_k)

    def _mock_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        mock_docs = [
            {
                "id": "esc-2021-vhd-01",
                "title": "Directives ESC 2021 - Auscultation des Souffles Cardiaques",
                "content": "Un souffle holo-systolique apexien irradiant vers l'aisselle est l'une des caractéristiques cliniques majeures de l'insuffisance mitrale. L'examen phonocardiographique complémentaire permet de quantifier l'amplitude B1-B2.",
                "source": "ESC Clinical Practice Guidelines 2021",
                "score": 0.92
            },
            {
                "id": "esc-2021-vhd-02",
                "title": "Directives ESC 2021 - Examen Clinique Cardiaque & Auscultation PCG",
                "content": "Les anomalies acoustiques du premier bruit (B1) et l'apparition de B3 ou B4 nécessitent une confirmation systématique par Échocardiographie Transthoracique (ETT).",
                "source": "ESC European Heart Journal 2021",
                "score": 0.87
            },
            {
                "id": "esc-2021-vhd-03",
                "title": "Recommandations Diagnostic Différentiel Bruits Cardiaques",
                "content": "Distinction entre souffle innocent (anfonctionnel) et souffle pathologique : les bruits diastoliques ou holosystoliques > grade 2/6 sont fortement prédictifs d'une lésion valvulaire sous-jacente.",
                "source": "Société Européenne de Cardiologie",
                "score": 0.81
            }
        ]
        return mock_docs[:top_k]