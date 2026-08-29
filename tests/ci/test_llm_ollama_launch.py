"""Tests for auto-launching a local `ollama serve` daemon from ChatOllama.

No mocks: the "already running" cases use pytest-httpserver, and the launch cases use a
real subprocess (a stand-in `ollama` executable on PATH that speaks enough of the Ollama
HTTP API to be probed).
"""

import asyncio
import json
import os
import socket
import stat
import sys
from pathlib import Path

import pytest

from browser_use.llm.ollama.chat import ChatOllama
from browser_use.llm.ollama.launch import (
	OLLAMA_INSTALL_URL,
	OllamaLaunchError,
	is_local_ollama_host,
	resolve_ollama_host,
	shutdown_ollama_servers,
)

# A stand-in for the real `ollama` binary: records every invocation to a sentinel file, and
# on `serve` binds $OLLAMA_HOST and answers /api/tags + /api/pull like the real daemon.
FAKE_OLLAMA = """#!{python}
import http.server, json, os, sys, time

with open(os.environ['FAKE_OLLAMA_SENTINEL'], 'a') as f:
	f.write(' '.join(sys.argv[1:]) + '\\n')

if sys.argv[1:2] != ['serve']:
	sys.exit(0)

time.sleep(float(os.environ.get('FAKE_OLLAMA_STARTUP_DELAY', '0')))

host = os.environ['OLLAMA_HOST'].rsplit('//', 1)[-1]
addr, _, port = host.partition(':')
models = json.loads(os.environ.get('FAKE_OLLAMA_MODELS', '[]'))


class Handler(http.server.BaseHTTPRequestHandler):
	def _json(self, payload):
		body = json.dumps(payload).encode()
		self.send_response(200)
		self.send_header('Content-Type', 'application/json')
		self.send_header('Content-Length', str(len(body)))
		self.end_headers()
		self.wfile.write(body)

	def do_GET(self):
		if self.path.startswith('/api/tags'):
			self._json({'models': [{'model': m} for m in models]})
		else:
			self.send_error(404)

	def do_POST(self):
		if self.path.startswith('/api/pull'):
			length = int(self.headers.get('Content-Length', 0))
			models.append(json.loads(self.rfile.read(length) or b'{}').get('model', ''))
			self._json({'status': 'success'})
		else:
			self.send_error(404)

	def log_message(self, *args):
		pass


http.server.ThreadingHTTPServer((addr, int(port)), Handler).serve_forever()
"""


def free_port() -> int:
	"""Grab a port that nothing is listening on (and immediately give it back)."""
	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
		sock.bind(('127.0.0.1', 0))
		return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def cleanup_launched_servers():
	"""Kill anything a test launched, so no stray daemon outlives the test session."""
	yield
	shutdown_ollama_servers()


@pytest.fixture
def sentinel(tmp_path: Path) -> Path:
	return tmp_path / 'invocations.txt'


@pytest.fixture
def fake_ollama_bin(tmp_path: Path, sentinel: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	"""Put a fake `ollama` executable on PATH and return its directory."""
	bin_dir = tmp_path / 'bin'
	bin_dir.mkdir()
	binary = bin_dir / 'ollama'
	binary.write_text(FAKE_OLLAMA.replace('{python}', sys.executable))
	binary.chmod(binary.stat().st_mode | stat.S_IEXEC)

	monkeypatch.setenv('PATH', str(bin_dir))
	monkeypatch.setenv('FAKE_OLLAMA_SENTINEL', str(sentinel))
	monkeypatch.delenv('OLLAMA_HOST', raising=False)
	return bin_dir


@pytest.fixture
def no_ollama_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""An empty PATH: `ollama` is not installed."""
	empty = tmp_path / 'empty-bin'
	empty.mkdir()
	monkeypatch.setenv('PATH', str(empty))
	monkeypatch.delenv('OLLAMA_HOST', raising=False)


def invocations(sentinel: Path) -> list[str]:
	return sentinel.read_text().splitlines() if sentinel.exists() else []


class TestHostResolution:
	def test_resolution_matches_the_ollama_client(self, monkeypatch: pytest.MonkeyPatch):
		"""Whatever host we probe/launch must be the host the ollama client actually talks to."""
		import httpx
		from ollama import AsyncClient

		monkeypatch.delenv('OLLAMA_HOST', raising=False)
		for host in (None, '', '1.2.3.4', ':56789', '1.2.3.4:56789', 'http://1.2.3.4', 'https://1.2.3.4:56789'):
			# compare as parsed URLs: httpx drops the default port, so the strings differ harmlessly
			ours = httpx.URL(resolve_ollama_host(host))
			theirs = AsyncClient(host=host)._client.base_url
			assert str(ours).rstrip('/') == str(theirs).rstrip('/'), host

	def test_default_host(self, monkeypatch: pytest.MonkeyPatch):
		monkeypatch.delenv('OLLAMA_HOST', raising=False)
		assert resolve_ollama_host(None) == 'http://127.0.0.1:11434'

	def test_ollama_host_env_var_is_honored(self, monkeypatch: pytest.MonkeyPatch):
		monkeypatch.setenv('OLLAMA_HOST', '127.0.0.1:9999')
		assert resolve_ollama_host(None) == 'http://127.0.0.1:9999'

	def test_locality(self):
		assert is_local_ollama_host('http://127.0.0.1:11434')
		assert is_local_ollama_host('http://localhost:11434')
		assert is_local_ollama_host('http://[::1]:11434')
		assert not is_local_ollama_host('http://10.1.2.3:11434')
		assert not is_local_ollama_host('https://ollama.example.com')


class TestAutoLaunchDisabled:
	async def test_off_by_default(self):
		assert ChatOllama(model='llama3.1:8b').auto_launch is False

	async def test_never_launches_when_disabled(self, fake_ollama_bin: Path, sentinel: Path):
		"""With auto_launch off, a dead server stays dead - we do not spawn anything."""
		llm = ChatOllama(model='llama3.1:8b', host=f'http://127.0.0.1:{free_port()}', timeout=1.0)

		await llm.ensure_server()

		assert invocations(sentinel) == []


class TestServerAlreadyRunning:
	async def test_detects_running_server_without_launching(self, httpserver, fake_ollama_bin: Path, sentinel: Path):
		httpserver.expect_request('/api/tags').respond_with_json({'models': [{'model': 'llama3.1:8b'}]})
		llm = ChatOllama(model='llama3.1:8b', host=httpserver.url_for('/'), auto_launch=True)

		await llm.ensure_server()

		assert invocations(sentinel) == []

	async def test_missing_model_raises_with_pull_instructions(self, httpserver, fake_ollama_bin: Path):
		httpserver.expect_request('/api/tags').respond_with_json({'models': [{'model': 'qwen3:8b'}]})
		llm = ChatOllama(model='llama3.1:8b', host=httpserver.url_for('/'), auto_launch=True)

		with pytest.raises(OllamaLaunchError, match='ollama pull llama3.1:8b'):
			await llm.ensure_server()

	async def test_auto_pull_fetches_the_missing_model(self, httpserver, fake_ollama_bin: Path):
		pulled: list[str] = []

		def handle_pull(request):
			from werkzeug.wrappers import Response

			pulled.append(json.loads(request.get_data())['model'])
			return Response(json.dumps({'status': 'success'}), content_type='application/json')

		httpserver.expect_request('/api/tags').respond_with_json({'models': []})
		httpserver.expect_request('/api/pull').respond_with_handler(handle_pull)
		llm = ChatOllama(model='llama3.1:8b', host=httpserver.url_for('/'), auto_launch=True, auto_pull=True)

		await llm.ensure_server()

		assert pulled == ['llama3.1:8b']


class TestLaunching:
	async def test_launches_server_when_down(self, fake_ollama_bin: Path, sentinel: Path, monkeypatch: pytest.MonkeyPatch):
		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		host = f'http://127.0.0.1:{free_port()}'
		llm = ChatOllama(model='llama3.1:8b', host=host, auto_launch=True)

		await llm.ensure_server()

		assert invocations(sentinel) == ['serve']
		# and the daemon it started is actually serving
		from ollama import AsyncClient

		assert [m.model for m in (await AsyncClient(host=host).list()).models] == ['llama3.1:8b']

	async def test_waits_for_a_slow_start(self, fake_ollama_bin: Path, monkeypatch: pytest.MonkeyPatch):
		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		monkeypatch.setenv('FAKE_OLLAMA_STARTUP_DELAY', '1.5')
		llm = ChatOllama(model='llama3.1:8b', host=f'http://127.0.0.1:{free_port()}', auto_launch=True)

		await llm.ensure_server()

	async def test_launches_only_once_for_concurrent_callers(
		self, fake_ollama_bin: Path, sentinel: Path, monkeypatch: pytest.MonkeyPatch
	):
		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		host = f'http://127.0.0.1:{free_port()}'
		clients = [ChatOllama(model='llama3.1:8b', host=host, auto_launch=True) for _ in range(4)]

		await asyncio.gather(*(llm.ensure_server() for llm in clients))

		assert invocations(sentinel) == ['serve']

	async def test_shutdown_stops_the_daemon_we_started(self, fake_ollama_bin: Path, monkeypatch: pytest.MonkeyPatch):
		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		host = f'http://127.0.0.1:{free_port()}'
		await ChatOllama(model='llama3.1:8b', host=host, auto_launch=True).ensure_server()

		shutdown_ollama_servers()

		from ollama import AsyncClient

		await asyncio.sleep(0.5)
		with pytest.raises(Exception):
			await AsyncClient(host=host, timeout=1.0).list()

	async def test_timeout_reports_the_daemons_own_error(self, fake_ollama_bin: Path, monkeypatch: pytest.MonkeyPatch):
		"""If the daemon dies on startup (port already taken), surface its stderr, not a bare timeout."""
		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
			taken.bind(('127.0.0.1', 0))
			taken.listen(1)
			host = f'http://127.0.0.1:{taken.getsockname()[1]}'
			llm = ChatOllama(model='llama3.1:8b', host=host, auto_launch=True, launch_timeout=10.0)

			with pytest.raises(OllamaLaunchError, match='ollama serve'):
				await llm.ensure_server()


class TestLaunchFailures:
	async def test_missing_binary_points_at_the_install_docs(self, no_ollama_bin: None):
		llm = ChatOllama(model='llama3.1:8b', host=f'http://127.0.0.1:{free_port()}', auto_launch=True)

		with pytest.raises(OllamaLaunchError, match=OLLAMA_INSTALL_URL):
			await llm.ensure_server()

	async def test_refuses_to_launch_for_a_remote_host(self, fake_ollama_bin: Path, sentinel: Path):
		llm = ChatOllama(model='llama3.1:8b', host='http://192.0.2.1:11434', auto_launch=True, timeout=0.25)

		with pytest.raises(OllamaLaunchError, match='192.0.2.1'):
			await llm.ensure_server()

		assert invocations(sentinel) == []


class TestAinvokeIntegration:
	async def test_ainvoke_launches_the_server_first(self, fake_ollama_bin: Path, sentinel: Path, monkeypatch):
		"""ainvoke() must not fail with a connection error just because the daemon was not up yet."""
		from browser_use.llm.exceptions import ModelProviderError
		from browser_use.llm.messages import UserMessage

		monkeypatch.setenv('FAKE_OLLAMA_MODELS', json.dumps(['llama3.1:8b']))
		llm = ChatOllama(model='llama3.1:8b', host=f'http://127.0.0.1:{free_port()}', auto_launch=True)

		# the fake daemon has no /api/chat, so this fails - but only after the server came up
		with pytest.raises(ModelProviderError):
			await llm.ainvoke([UserMessage(content='hi')])

		assert invocations(sentinel) == ['serve']


def test_no_env_leak():
	"""Sanity: the fixtures above must not leave OLLAMA_HOST set for other test modules."""
	assert 'FAKE_OLLAMA_SENTINEL' not in os.environ
