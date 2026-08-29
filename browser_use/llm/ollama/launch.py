"""Launch and health-check a local Ollama server.

`ChatOllama` talks to an Ollama HTTP server, it does not own one, so a user who has not run
`ollama serve` in another terminal gets a bare connection error on the first LLM call. This
module closes that gap the same way `LocalBrowserWatchdog` closes it for Chrome: probe the
host, spawn the daemon if nothing answers, and poll until it is serving.

Every process started here is tracked and terminated at interpreter exit; a server that was
already running is left alone.
"""

import asyncio
import atexit
import logging
import os
import shutil
import time
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx
from ollama import AsyncClient as OllamaAsyncClient

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = 'http://127.0.0.1:11434'
OLLAMA_INSTALL_URL = 'https://ollama.com/download'
DEFAULT_OLLAMA_BINARY = 'ollama'
DEFAULT_LAUNCH_TIMEOUT = 30.0
"""Seconds to wait for a freshly spawned `ollama serve` to start answering."""
DEFAULT_PROBE_TIMEOUT = 5.0
"""Seconds to wait on a single "is the server up?" request."""

_POLL_INTERVAL = 0.2
_STDERR_TAIL_LINES = 20
_LOCAL_HOSTNAMES = frozenset({'127.0.0.1', 'localhost', '0.0.0.0', '::1', ''})

# errors that mean "nothing is answering there", as opposed to "the server said no"
_UNREACHABLE = (ConnectionError, httpx.HTTPError, OSError)

try:
	from ollama._client import _parse_host as _ollama_parse_host
except ImportError:  # pragma: no cover - only reachable if ollama moves its internals
	_ollama_parse_host = None


class OllamaLaunchError(Exception):
	"""Raised when a local Ollama server could not be reached, started, or does not have the model."""


@dataclass
class _LaunchedServer:
	"""An `ollama serve` process that we started (and are therefore responsible for)."""

	host: str
	process: asyncio.subprocess.Process
	stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=_STDERR_TAIL_LINES))
	drain_task: asyncio.Task[None] | None = None


_launched_servers: dict[str, _LaunchedServer] = {}
_launch_locks: dict[tuple[int, str], asyncio.Lock] = {}


def _fallback_parse_host(host: str | None) -> str:  # pragma: no cover - see _ollama_parse_host
	"""Minimal stand-in for ollama's own host parsing, used only if their internals move."""
	raw = (host or '').strip() or DEFAULT_OLLAMA_HOST
	if '://' not in raw:
		raw = f'http://{raw}'
	split = urlsplit(raw)
	hostname = split.hostname or '127.0.0.1'
	port = split.port or (443 if split.scheme == 'https' else 11434)
	return f'{split.scheme}://{f"[{hostname}]" if ":" in hostname else hostname}:{port}'


def resolve_ollama_host(host: str | None = None) -> str:
	"""Resolve `host` to the base URL the ollama client would actually use.

	Applies the same rules as the client itself (the `OLLAMA_HOST` env var, the default
	:11434 port, an implicit http:// scheme) so that the server we probe and launch is
	always the server the client then talks to.
	"""
	raw = host or os.getenv('OLLAMA_HOST')
	resolved = _ollama_parse_host(raw) if _ollama_parse_host is not None else _fallback_parse_host(raw)
	assert resolved.startswith(('http://', 'https://')), f'could not resolve Ollama host from {host!r}'
	return resolved


def is_local_ollama_host(host: str | None = None) -> bool:
	"""Whether `host` points at this machine, i.e. whether we could start a server for it."""
	hostname = urlsplit(resolve_ollama_host(host)).hostname or ''
	return hostname.lower() in _LOCAL_HOSTNAMES


def _client(host: str, timeout: float | httpx.Timeout | None) -> OllamaAsyncClient:
	return OllamaAsyncClient(host=host, timeout=timeout)


async def is_ollama_server_running(host: str | None = None, timeout: float | httpx.Timeout | None = None) -> bool:
	"""Whether an Ollama server is answering at `host`."""
	client = _client(resolve_ollama_host(host), DEFAULT_PROBE_TIMEOUT if timeout is None else timeout)
	try:
		await client.list()
		return True
	except _UNREACHABLE:
		return False


async def ensure_ollama_server(
	host: str | None = None,
	*,
	probe_timeout: float | httpx.Timeout | None = None,
	launch_timeout: float = DEFAULT_LAUNCH_TIMEOUT,
	binary: str = DEFAULT_OLLAMA_BINARY,
) -> str:
	"""Make sure an Ollama server is answering at `host`, starting `ollama serve` if it is not.

	Returns the resolved host. Raises `OllamaLaunchError` if no server is reachable and none
	can be started here (remote host, or no `ollama` binary installed).
	"""
	resolved = resolve_ollama_host(host)

	async with _lock_for(resolved):
		if await is_ollama_server_running(resolved, timeout=probe_timeout):
			return resolved

		if not is_local_ollama_host(resolved):
			raise OllamaLaunchError(
				f'No Ollama server is answering at {resolved}, and it is not a local address so one cannot be '
				'started from here. Start Ollama on that machine, or point host= at a local server.'
			)

		executable = shutil.which(binary)
		if not executable:
			raise OllamaLaunchError(
				f'No Ollama server is answering at {resolved} and no {binary!r} executable was found on PATH to '
				f'start one. Install Ollama ({OLLAMA_INSTALL_URL}), or start the server yourself with `ollama serve`.'
			)

		await _spawn_server(executable, resolved, launch_timeout=launch_timeout, probe_timeout=probe_timeout)
		return resolved


async def ensure_ollama_model(
	model: str,
	host: str | None = None,
	*,
	auto_pull: bool = False,
	timeout: float | httpx.Timeout | None = None,
) -> None:
	"""Check that `model` is available on the server, pulling it first if `auto_pull` is set."""
	resolved = resolve_ollama_host(host)
	client = _client(resolved, timeout)

	available = {tag for tag in (m.model for m in (await client.list()).models) if tag}
	if _tagged(model) in {_tagged(tag) for tag in available}:
		return

	if not auto_pull:
		installed = ', '.join(sorted(available)) or 'none'
		raise OllamaLaunchError(
			f'The Ollama server at {resolved} does not have model {model!r} (installed: {installed}). '
			f'Pull it with `ollama pull {model}`, or pass auto_pull=True to fetch it automatically.'
		)

	logger.info(f'🦙 Pulling Ollama model {model} (this can take a while on first run)...')
	await client.pull(model)


def shutdown_ollama_servers() -> None:
	"""Terminate every `ollama serve` process this library started. Registered to run at exit."""
	for host in list(_launched_servers):
		_terminate(_launched_servers.pop(host))


atexit.register(shutdown_ollama_servers)


def _tagged(model: str) -> str:
	"""`ollama pull llama3` installs `llama3:latest`, so compare on the explicit tag."""
	return model if ':' in model else f'{model}:latest'


def _lock_for(host: str) -> asyncio.Lock:
	"""One launch lock per host, so concurrent callers spawn at most one server."""
	# keyed by loop as well: a Lock binds to the loop that first awaits it
	key = (id(asyncio.get_running_loop()), host)
	lock = _launch_locks.get(key)
	if lock is None:
		lock = _launch_locks[key] = asyncio.Lock()
	return lock


async def _spawn_server(
	executable: str,
	host: str,
	*,
	launch_timeout: float,
	probe_timeout: float | httpx.Timeout | None,
) -> _LaunchedServer:
	"""Start `ollama serve` bound to `host` and wait until it is answering."""
	process = await asyncio.create_subprocess_exec(
		executable,
		'serve',
		stdout=asyncio.subprocess.DEVNULL,
		stderr=asyncio.subprocess.PIPE,
		env={**os.environ, 'OLLAMA_HOST': host},
		start_new_session=True,  # keep the daemon off the parent's terminal signals, we stop it explicitly
	)
	server = _LaunchedServer(host=host, process=process)
	if process.stderr is not None:
		# drain continuously: an unread pipe fills up and would block the daemon mid-log
		server.drain_task = asyncio.create_task(_drain_stderr(process.stderr, server.stderr_tail))
	_launched_servers[host] = server
	logger.info(f'🦙 Started `ollama serve` (pid={process.pid}) on {host}')

	try:
		await _wait_until_serving(server, launch_timeout=launch_timeout, probe_timeout=probe_timeout)
	except OllamaLaunchError:
		_terminate(_launched_servers.pop(host, server))
		raise
	return server


async def _wait_until_serving(
	server: _LaunchedServer,
	*,
	launch_timeout: float,
	probe_timeout: float | httpx.Timeout | None,
) -> None:
	client = _client(server.host, DEFAULT_PROBE_TIMEOUT if probe_timeout is None else probe_timeout)
	deadline = time.monotonic() + launch_timeout

	while time.monotonic() < deadline:
		if server.process.returncode is not None:
			raise OllamaLaunchError(
				f'`ollama serve` exited with code {server.process.returncode} before it started listening '
				f'on {server.host}.{_log_pretty_stderr(server)}'
			)
		try:
			await client.list()
			logger.debug(f'🦙 Ollama server ready on {server.host}')
			return
		except _UNREACHABLE:
			await asyncio.sleep(_POLL_INTERVAL)

	raise OllamaLaunchError(
		f'`ollama serve` did not start listening on {server.host} within {launch_timeout}s.{_log_pretty_stderr(server)}'
	)


async def _drain_stderr(stream: asyncio.StreamReader, tail: deque[str]) -> None:
	try:
		while True:
			line = await stream.readline()
			if not line:
				return
			tail.append(line.decode(errors='replace').rstrip())
	except (ValueError, OSError):  # oversized line or closed pipe: stop tailing, the server is fine
		return


def _log_pretty_stderr(server: _LaunchedServer) -> str:
	if not server.stderr_tail:
		return ''
	return '\n\nLast output from `ollama serve`:\n' + '\n'.join(f'  {line}' for line in server.stderr_tail)


def _terminate(server: _LaunchedServer) -> None:
	if server.drain_task is not None:
		server.drain_task.cancel()

	process = server.process
	if process.returncode is not None:
		return
	try:
		# asyncio's child watcher reaps it for us once it exits, no wait() needed here
		process.terminate()
	except (ProcessLookupError, AssertionError):  # already gone, or the transport is closed
		return
