import json
import logging
from typing import Any, Dict, Optional, Type, TypeVar
import httpx
from pydantic import BaseModel, ValidationError
from app.config import settings

logger = logging.getLogger("agent-orchestrator.llm_client")

T = TypeVar("T", bound=BaseModel)
STRUCTURED_OUTPUT_ATTEMPTS = 2


class StructuredOutputError(ValueError):
    """Raised when Ollama cannot produce a response matching the requested schema."""


class LLMClient:
    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or settings.llm_server_url).rstrip("/")

    async def generate(
        self,
        prompt: str,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Sends a non-streaming generation request to the Ollama API."""
        if settings.mock_mode:
            return self._mock_generate(prompt)

        try:
            payload = {
                "model": settings.llm_model,
                "prompt": prompt,
                "stream": False,
            }
            if response_format is not None:
                payload["format"] = response_format

            async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Ollama response must be a JSON object")
                generated_text = data.get("response")
                if not isinstance(generated_text, str):
                    raise ValueError("Ollama response does not contain a text 'response' field")
                return generated_text
        except httpx.HTTPError:
            logger.exception("Ollama request failed")
            raise

    async def generate_structured(self, prompt: str, target_schema: Type[T]) -> T:
        """Generates a schema-constrained response and validates it before returning."""
        schema = target_schema.model_json_schema()
        schema_text = json.dumps(schema, ensure_ascii=False)
        full_prompt = (
            f"{prompt}\n\n"
            "Réponds avec un seul objet JSON conforme exactement au schéma ci-dessous. "
            "Utilise les noms de propriétés tels quels, sans enveloppe ni texte ajouté.\n"
            f"Schéma JSON:\n{schema_text}"
        )
        last_error: Optional[Exception] = None

        for attempt in range(1, STRUCTURED_OUTPUT_ATTEMPTS + 1):
            attempt_prompt = full_prompt
            if last_error is not None:
                attempt_prompt += (
                    "\n\nLa réponse précédente ne respectait pas le format JSON "
                    "ou le schéma demandé. Régénère un unique objet conforme, "
                    "sans propriété supplémentaire."
                )

            raw_text = await self.generate(attempt_prompt, response_format=schema)
            try:
                data = self._extract_json_object(raw_text)
                return target_schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as err:
                last_error = err
                logger.warning(
                    "Ollama structured output attempt %s/%s failed for %s: %s",
                    attempt,
                    STRUCTURED_OUTPUT_ATTEMPTS,
                    target_schema.__name__,
                    self._structured_error_summary(err),
                )

        assert last_error is not None
        raise StructuredOutputError(
            f"Ollama output failed JSON parsing or {target_schema.__name__} "
            f"validation after {STRUCTURED_OUTPUT_ATTEMPTS} attempts: "
            f"{self._structured_error_summary(last_error)}"
        ) from last_error

    @staticmethod
    def _extract_json_object(raw_text: str) -> Dict[str, Any]:
        """Extract one JSON object from output that may contain surrounding prose."""
        decoder = json.JSONDecoder()
        for index, character in enumerate(raw_text):
            if character not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(raw_text, index)
            except json.JSONDecodeError:
                continue
            if not isinstance(value, dict):
                raise json.JSONDecodeError(
                    "Expected a top-level JSON object",
                    raw_text,
                    index,
                )
            return value

        raise json.JSONDecodeError("No JSON object found", raw_text, 0)

    @staticmethod
    def _structured_error_summary(error: Optional[Exception]) -> str:
        if isinstance(error, ValidationError):
            return "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['type']}"
                for item in error.errors(include_input=False)
            )
        if isinstance(error, json.JSONDecodeError):
            return f"invalid JSON: {error.msg}"
        return str(error) if error is not None else "unknown validation error"

    def _mock_generate(self, prompt: str) -> str:
        p_lower = prompt.lower()
        auditor_response = {
            "approved": True,
            "rag_grounded": True,
            "safety_compliant": True,
            "critique_notes": "Analyse médicale cohérente, conforme aux recommandations ESC 2021 avec clause de non-responsabilité incluse.",
            "score": 0.95
        }
        if "analyste" in p_lower or "analyse la demande" in p_lower:
            return json.dumps({
                "problem_summary": "Présence de souffle systolique à l'auscultation cardiaque avec anomalie acoustique.",
                "key_symptoms_and_features": ["Souffle systolique", "Bruit B1/B2 altéré", "Fréquence cardiaque irrégulière"],
                "rag_search_query": "Recommandations ESC auscultation souffle systolique valvulopathie",
                "urgency_level": "MEDIUM"
            })
        elif "auditoutput" in p_lower:
            return json.dumps(auditor_response)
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
            return json.dumps(auditor_response)
        return "Réponse de synthèse médicale mock."
