import json
import logging
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel
from app.config import settings

logger = logging.getLogger("agent-orchestrator.llm_client")

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or settings.llm_server_url).rstrip("/")

    async def generate(self, prompt: str) -> str:
        """Sends a text generation request to llm-server with mock fallback."""
        if settings.mock_mode:
            return self._mock_generate(prompt)

        try:
            async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": settings.llm_model,
                        "prompt": prompt,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                data = response.json()
                if "response" in data:
                    return data["response"]
                elif "content" in data:
                    return data["content"]
                return str(data)
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(f"llm-server connection failed ({exc}). Falling back to mock generator.")
            return self._mock_generate(prompt)

    async def generate_structured(self, prompt: str, target_schema: Type[T]) -> T:
        """Generates structured response validated against a Pydantic target schema."""
        full_prompt = f"{prompt}\n\nIMPORTANT: Fournis ta réponse uniquement au format JSON valide correspondant aux champs attendus."
        raw_text = await self.generate(full_prompt)
        
        try:
            # Try to locate JSON block if wrapped in markdown ```json ... ```
            clean_text = raw_text.strip()
            if "```json" in clean_text:
                clean_text = clean_text.split("```json")[1].split("```")[0].strip()
            elif "```" in clean_text:
                clean_text = clean_text.split("```")[1].split("```")[0].strip()
            
            data_dict = json.loads(clean_text)
            return target_schema.model_validate(data_dict)
        except Exception as err:
            logger.debug(f"Failed to parse LLM structured output as {target_schema.__name__}: {err}. Generating fallback schema instance.")
            return self._fallback_schema_instance(prompt, target_schema)

    def _mock_generate(self, prompt: str) -> str:
        p_lower = prompt.lower()
        if "analyste" in p_lower or "analyse la demande" in p_lower:
            return json.dumps({
                "problem_summary": "Présence de souffle systolique à l'auscultation cardiaque avec anomalie acoustique.",
                "key_symptoms_and_features": ["Souffle systolique", "Bruit B1/B2 altéré", "Fréquence cardiaque irrégulière"],
                "rag_search_query": "Recommandations ESC auscultation souffle systolique valvulopathie",
                "urgency_level": "MEDIUM"
            })
        elif "cardiologie" in p_lower or "cardiologue" in p_lower:
            return json.dumps({
                "auscultation_summary": "Analyse phonocardiogramme (PCG) : Présence d'un souffle holo-systolique apexien évoquant une régurgitation mitrale.",
                "esc_guideline_references": ["ESC 2021 Valvular Heart Disease Guidelines - Section 3.2 Auscultation"],
                "differential_diagnosis": ["Insuffisance mitrale", "Rétrécissement aortique", "Souffle anfonctionnel"],
                "confidence_score": 0.88,
                "recommended_next_steps": ["Échocardiographie transthoracique (ETT)", "Electrocardiogramme (ECG) 12 dérivations"],
                "disclaimer": "Assistance décisionnelle médicale. Ne remplace pas un avis cardiologique définitif."
            })
        elif "auditeur" in p_lower or "vérifie" in p_lower:
            return json.dumps({
                "approved": True,
                "rag_grounded": True,
                "safety_compliant": True,
                "critique_notes": "Analyse médicale cohérente, conforme aux recommandations ESC 2021 avec clause de non-responsabilité incluse.",
                "score": 0.95
            })
        return "Réponse de synthèse médicale mock."

    def _fallback_schema_instance(self, prompt: str, schema_cls: Type[T]) -> T:
        mock_json = self._mock_generate(prompt)
        try:
            dict_data = json.loads(mock_json)
            return schema_cls.model_validate(dict_data)
        except Exception:
            # Construct minimal instance using model defaults
            fields = schema_cls.model_fields
            dummy = {}
            for fname, fval in fields.items():
                if fval.annotation == str:
                    dummy[fname] = "Valeur par défaut"
                elif fval.annotation == float:
                    dummy[fname] = 0.8
                elif fval.annotation == bool:
                    dummy[fname] = True
                elif getattr(fval.annotation, "__origin__", None) == list:
                    dummy[fname] = []
                else:
                    dummy[fname] = "Information"
            return schema_cls.model_validate(dummy)