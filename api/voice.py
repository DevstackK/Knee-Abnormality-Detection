from __future__ import annotations

from fastapi import HTTPException
import httpx

from .schema import VoiceExplanationRequest


async def synthesize_voice_explanation(
    payload: VoiceExplanationRequest,
    api_key: str,
    voice_id: str,
    model_id: str,
) -> bytes:
    if not payload.clinician_approved:
        raise HTTPException(status_code=400, detail="Clinician approval is required before voice generation.")
    if not api_key:
        raise HTTPException(status_code=503, detail="ELEVENLABS_API_KEY is not configured on the server.")

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    body = {
        "text": payload.script,
        "model_id": model_id,
        "voice_settings": {
            "stability": 0.55,
            "similarity_boost": 0.75,
            "style": 0.0,
            "use_speaker_boost": True,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            response = await client.post(
                url,
                params={"output_format": "mp3_44100_128"},
                headers={
                    "xi-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=body,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Voice service request failed: {exc}") from exc

    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Voice service error: {response.text[:500]}")
    return response.content
