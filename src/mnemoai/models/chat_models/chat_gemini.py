"""Native Gemini chat with count-only preflight for the complete tool-bound prompt."""

import httpx
from google.genai import _common, models, types
from langchain_google_genai import ChatGoogleGenerativeAI

from mnemoai.models.providers.gemini import model_resource, model_url


class ChatGemini(ChatGoogleGenerativeAI):
    def count_request_tokens(self, messages, binding) -> int | None:
        # The SDK's Developer API count_tokens(contents=...) omits system
        # instructions and tools. REST also accepts a full GenerateContentRequest.
        if self.client is None or self.google_api_key is None:
            return None
        request = self._prepare_request(messages, **binding)
        params = types._GenerateContentParameters(**request)
        body = models._GenerateContentParameters_to_mldev(
            self.client.models._api_client, params, None, params
        )
        body.pop("_url", None)
        body["model"] = model_resource(self.model)
        wire = _common.encode_unserializable_types(_common.convert_to_dict(body))
        try:
            response = httpx.post(
                model_url(self.model) + ":countTokens",
                headers={"x-goog-api-key": self.google_api_key.get_secret_value()},
                json={"generateContentRequest": wire},
                timeout=8,
            )
            response.raise_for_status()
            return response.json().get("totalTokens")
        except httpx.HTTPError:
            return None  # Use normal reply usage when countTokens is unavailable.
