from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar, overload

import httpx
from ollama import AsyncClient as OllamaAsyncClient
from ollama import Options
from pydantic import BaseModel

from browser_use.llm.base import BaseChatModel
from browser_use.llm.exceptions import ModelProviderError
from browser_use.llm.messages import BaseMessage
from browser_use.llm.ollama.launch import (
	DEFAULT_LAUNCH_TIMEOUT,
	ensure_ollama_model,
	ensure_ollama_server,
)
from browser_use.llm.ollama.serializer import OllamaMessageSerializer
from browser_use.llm.views import ChatInvokeCompletion

T = TypeVar('T', bound=BaseModel)


@dataclass
class ChatOllama(BaseChatModel):
	"""
	A wrapper around Ollama's chat model.
	"""

	model: str

	# # Model params
	# TODO (matic): Why is this commented out?
	# temperature: float | None = None

	# Client initialization parameters
	host: str | None = None
	timeout: float | httpx.Timeout | None = None
	client_params: dict[str, Any] | None = None
	ollama_options: Mapping[str, Any] | Options | None = None

	# Local server management
	auto_launch: bool = False
	"""Start `ollama serve` if nothing is answering at `host` (local hosts only)."""
	auto_pull: bool = False
	"""Pull the model on the server if it is not installed yet, instead of raising. Needs auto_launch."""
	launch_timeout: float = DEFAULT_LAUNCH_TIMEOUT
	"""Seconds to wait for a server we started to begin answering."""

	_server_ready: bool = field(default=False, init=False, repr=False, compare=False)

	# Static
	@property
	def provider(self) -> str:
		return 'ollama'

	def _get_client_params(self) -> dict[str, Any]:
		"""Prepare client parameters dictionary."""
		return {
			'host': self.host,
			'timeout': self.timeout,
			'client_params': self.client_params,
		}

	def get_client(self) -> OllamaAsyncClient:
		"""
		Returns an OllamaAsyncClient client.
		"""
		return OllamaAsyncClient(host=self.host, timeout=self.timeout, **self.client_params or {})

	@property
	def name(self) -> str:
		return self.model

	async def ensure_server(self) -> None:
		"""Make sure a server with this model is reachable, launching one if `auto_launch` is set.

		Idempotent and safe to call concurrently: at most one `ollama serve` is started per host.
		Does nothing when `auto_launch` is off, which is the default.
		"""
		if not self.auto_launch or self._server_ready:
			return

		host = await ensure_ollama_server(self.host, probe_timeout=self.timeout, launch_timeout=self.launch_timeout)
		await ensure_ollama_model(self.model, host=host, auto_pull=self.auto_pull, timeout=self.timeout)
		self._server_ready = True

	@overload
	async def ainvoke(
		self, messages: list[BaseMessage], output_format: None = None, **kwargs: Any
	) -> ChatInvokeCompletion[str]: ...

	@overload
	async def ainvoke(self, messages: list[BaseMessage], output_format: type[T], **kwargs: Any) -> ChatInvokeCompletion[T]: ...

	async def ainvoke(
		self, messages: list[BaseMessage], output_format: type[T] | None = None, **kwargs: Any
	) -> ChatInvokeCompletion[T] | ChatInvokeCompletion[str]:
		ollama_messages = OllamaMessageSerializer.serialize_messages(messages)

		try:
			await self.ensure_server()

			if output_format is None:
				response = await self.get_client().chat(
					model=self.model,
					messages=ollama_messages,
					options=self.ollama_options,
				)

				return ChatInvokeCompletion(completion=response.message.content or '', usage=None)
			else:
				schema = output_format.model_json_schema()

				response = await self.get_client().chat(
					model=self.model,
					messages=ollama_messages,
					format=schema,
					options=self.ollama_options,
				)

				completion = response.message.content or ''
				if output_format is not None:
					completion = output_format.model_validate_json(completion)

				return ChatInvokeCompletion(completion=completion, usage=None)

		except Exception as e:
			raise ModelProviderError(message=str(e), model=self.name) from e
