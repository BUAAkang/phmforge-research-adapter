"""Run a coding agent with training-only data and a task-scoped model relay."""
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit

from . import config as run_config
from .data import file_sha256, write_json
from .runner import _ready, evaluate, train_reference, workspace


def _credited_wait_seconds(run):
    """Model wait time (request -> first response byte) the budget clock skips.

    Reads the task gateway's accounting: completed waits plus every in-flight
    request still awaiting its first byte. Returns None on a transient read or
    parse failure so the caller can keep the last good sample.
    """
    try:
        state = json.loads((run/'model_gateway/agent/status.json').read_text())
    except (OSError, ValueError):
        return None
    now = time.monotonic()
    pending = sum(max(0.0, now-t) for t in state.get('pending_wait_starts', []))
    return float(state.get('response_wait_seconds', 0.0)) + pending


def session_prompt(timeout, smoke, prefix=None):
    """The goal text given to every agent flavor (coding CLIs and planexec alike)."""
    if prefix:
        prompt = prefix + f' Your total session budget is {timeout} seconds. '
    else:
        prompt = ('Read /app/TASK.md. A genuinely trained initial solution is in /app/submission. '
                  'Inspect the task, training and development data, and use the PHMForge MCP tools or local code as appropriate. '
                  'You may retain, modify or replace the initial submission. Save a complete executable submission in '
                  '/app/submission/solution.py and any required model files in that directory. '
                  f'The whole session is limited to {timeout} seconds, including preparation and submission; '
                  'choose bounded analyses and leave enough time to submit. '
                  'Do not use final data or infer physical safety claims. Report what you did and its limitations.')
    if smoke:
        prompt += (' This is only an engineering smoke test, not a scientific comparison. '
                   'Inspect the task and the initial submission, call an MCP read tool, and then retain '
                   'the existing executable submission. Do not run broad model searches or long training jobs. '
                   'Finish promptly and report that this was an infrastructure check.')
    return prompt


def run_agent(data_root, run_dir, cli, base_url, epochs=1, timeout=run_config.TIMEOUT,
              max_requests=run_config.MAX_REQUESTS, max_input_tokens=run_config.MAX_INPUT_TOKENS,
              max_output_tokens=run_config.MAX_OUTPUT_TOKENS,
              max_output_per_request=run_config.MAX_OUTPUT_PER_REQUEST, smoke=False, _context=None,
              ignore_response_delay=run_config.ALLOW_RESPONSE_DELAY_IGNORED, scenario_task_id=None,
              research_alternative=False):
    """Develop a submission without mounting holdout data; then cold-score it.

    The Responses-compatible provider and credentials remain in the outer
    process. The agent can use only the task-scoped relay in its network namespace.
    """
    if _context and scenario_task_id:
        raise ValueError('Historical replay context and source scenario cannot be combined')
    if scenario_task_id:
        from .scenario import case_data
        _, root = case_data(scenario_task_id, data_root, research_alternative)
        _, meta = _ready(root)
        meta = {**meta, 'task_id': scenario_task_id}
    else:
        root, meta = (_context['root'], _context['meta']) if _context else _ready(data_root)
    run, cli = Path(run_dir).resolve(), Path(cli).resolve()
    if run.exists():
        raise FileExistsError(run)
    if run.is_relative_to(root) or root.is_relative_to(run):
        raise ValueError('Run directory and evaluation data root must be separate')
    url = urlsplit(base_url)
    if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Model base URL must be HTTPS and contain no credentials, query, or fragment')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise ValueError('Set DEEPSEEK_API_KEY in the environment of the outer process')
    if not cli.is_file() or not os.access(cli, os.X_OK):
        raise FileNotFoundError('Supply the native executable of a compatible agent CLI (Codex CLI or opencode)')
    if min(epochs, timeout, max_requests, max_input_tokens, max_output_tokens, max_output_per_request) < 1:
        raise ValueError('All training, time, and model budgets must be positive')
    bwrap = shutil.which('bwrap')
    if not bwrap:
        raise FileNotFoundError('bubblewrap is required for isolated agent execution')
    probe = subprocess.run([str(cli), '--version'], capture_output=True, text=True, timeout=15, check=True)
    # pi prints its version on stderr; the native CLIs print on stdout.
    version = probe.stdout.strip() or probe.stderr.strip()
    cli_root = cli.resolve().parent
    if version.startswith('codex-cli '):
        flavor = 'codex'
    elif (cli_root/'node_modules'/'@mariozechner'/'pi-coding-agent').is_dir():
        flavor, version = 'pi', 'pi '+version
    elif (cli_root/'node_modules'/'@deepseek-ai'/'dsh').is_dir():
        flavor, version = 'dsh', 'dsh '+version
    elif re.fullmatch(r'\d+(\.\d+){2}([-.+][0-9A-Za-z.-]+)?', version):
        flavor = 'opencode'
        version = 'opencode '+version
    else:
        raise ValueError('Expected a native Codex CLI, opencode, pi, or dsh executable')
    run.mkdir(parents=True)
    ws = run/'workspace'
    socket_path = run/'model.sock'
    if len(os.fsencode(socket_path)) >= 104:
        raise ValueError('Run path is too long for a Unix-domain model gateway socket')
    for name in ['client-home', 'gateway', 'logs']:
        (run/name).mkdir()
    meta_protocol = {'task_id':meta['task_id'], 'dataset':meta['dataset'],
        'model_requested':'deepseek-flash', 'provider_base_url':base_url.rstrip('/'),
        'cli_flavor':flavor, 'cli_version':version, 'cli_sha256':file_sha256(cli), 'timeout_seconds':timeout,
        'response_delay_ignored':bool(ignore_response_delay),
        'timeout_clock':('wall-clock minus model request first-byte wait' if ignore_response_delay else 'wall-clock'),
        'gateway_upstream_read_timeout':run_config.GATEWAY_UPSTREAM_TIMEOUT,
        'max_requests':max_requests, 'max_total_input_tokens_admission_threshold':max_input_tokens,
        'max_total_output_tokens':max_output_tokens, 'max_output_per_request':max_output_per_request,
        'network':'isolated namespace with task-scoped Responses relay',
        'development_data':'training and development only', 'final_observations_and_labels_in_development':False,
        'starter': 'historical submitted program' if _context else 'genuinely fitted reference, independently replaceable',
        'starter_epochs':None if _context else epochs,
        'mode':'engineering smoke test' if smoke else 'open research task',
        'actual_returned_model_ids':'see model_gateway status and receipts',
        'scope':'engineering / research adaptation, not an official PHMForge score',
        'created_utc':datetime.now(timezone.utc).isoformat()}
    write_json(run/'PROTOCOL.json', meta_protocol)
    if _context:
        starter = _context['prepare'](ws)
    else:
        if scenario_task_id:
            from .scenario import create_workspace
            create_workspace(scenario_task_id, root, ws, research_alternative)
        else:
            workspace(root, ws)
        starter = train_reference(root, ws/'submission', epochs)
    for name in ['tmp', 'mpl', 'xdg']:
        (ws/'.runtime'/name).mkdir(parents=True)
    submission_path = '/app' if _context else '/app/submission'
    (ws/'AGENTS.md').write_text('Use only the provided training and development files. Keep all temporary files in /app/.runtime. Final inputs, labels and scores are unavailable. Submit executable code and any model files under '+submission_path+'.\n')
    prompt = session_prompt(timeout, smoke, _context['prompt'] if _context else None)
    (run/'PROMPT.txt').write_text(prompt+'\n')
    write_json(run/'MODEL_GATEWAY_CONFIG.json', {'routes':[{'job':'agent','socket':str(socket_path)}],
        'base_url':base_url.rstrip('/'), 'max_requests':max_requests, 'max_input_tokens':max_input_tokens,
        'max_output_tokens':max_output_tokens, 'max_output_per_request':max_output_per_request,
        'upstream_read_timeout':run_config.GATEWAY_UPSTREAM_TIMEOUT,
        'max_inflight':run_config.MAX_INFLIGHT,
        'concurrent_queue_seconds':run_config.CONCURRENT_QUEUE_SECONDS,
        'model':'deepseek-flash', 'credential_source':'outer environment, never agent namespace',
        'input_budget_limit':'stop admitting new requests after completed usage crosses threshold'})
    tools = Path(__file__).resolve().parents[1]
    gateway = Path(__file__).resolve().with_name('gateway.py')
    python = Path(os.path.abspath(sys.executable))
    inner_python = '/opt/python312/bin/python3.12' if _context else str(python)
    package_mount = '/release' if _context else '/tools'
    extra = []
    for val in os.environ.get('PYTHONPATH','').split(os.pathsep):
        if val:
            p = Path(val).resolve()
            if not p.is_dir() or p == Path('/') or root.is_relative_to(p) or p.is_relative_to(root):
                raise ValueError('Unsafe PYTHONPATH entry in agent runtime')
            extra.append(p)
    py_path = '/opt/phm_python/extra:/tools:/release' if _context else ':'.join(['/tools']+[str(p) for p in extra])
    config = f'''default_permissions = "phm-offline"
model_catalog_json = "{package_mount}/phmforge_bench/resources/deepseek_model_catalog.json"
model = "deepseek-flash"
model_provider = "isolated_deepseek"
model_reasoning_effort = "max"
web_search = "disabled"
approval_policy = "never"
[model_providers.isolated_deepseek]
name = "Task-scoped model relay"
base_url = "http://127.0.0.1:47777/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = {run_config.CODEX_REQUEST_MAX_RETRIES}
stream_max_retries = {run_config.CODEX_STREAM_MAX_RETRIES}
stream_idle_timeout_ms = {run_config.CODEX_STREAM_IDLE_TIMEOUT_MS}
[features]
apps = false
multi_agent = false
[shell_environment_policy]
exclude = ["DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"]
[permissions.phm-offline.filesystem]
":root" = "write"
":tmpdir" = "write"
[permissions.phm-offline.filesystem.":workspace_roots"]
"." = "write"
[permissions.phm-offline.network]
enabled = false
[mcp_servers.phmforge]
command = {json.dumps(inner_python)}
args = ["-B", "/tools/verified_benchmark_worker.py", "--family", "forge", "--data", "/data", "--output", "/app/artifacts", "--transport", "mcp"]
required = true
env = {{ PYTHONPATH = {json.dumps(py_path)}, PYTHONDONTWRITEBYTECODE = "1", OMP_NUM_THREADS = "2", OPENBLAS_NUM_THREADS = "1", TMPDIR = "/app/.runtime/tmp", TMP = "/app/.runtime/tmp", TEMP = "/app/.runtime/tmp", MPLCONFIGDIR = "/app/.runtime/mpl", XDG_CACHE_HOME = "/app/.runtime/xdg" }}
startup_timeout_sec = 60
tool_timeout_sec = {run_config.CODEX_TOOL_TIMEOUT_SEC}
'''
    if flavor == 'pi':
        (run/'client-home'/'.pi'/'agent').mkdir(parents=True, exist_ok=True)
        pi_models = {'providers':{'relay':{
            'baseUrl':'http://127.0.0.1:47777/v1', 'api':'openai-responses', 'apiKey':'task-scoped-relay',
            'models':[{'id':'deepseek-flash', 'name':'DeepSeek Flash (task-scoped relay)',
                       'contextWindow':1048576, 'maxTokens':max_output_per_request}]}}}
        (run/'client-home'/'.pi'/'agent'/'models.json').write_text(
            json.dumps(pi_models, ensure_ascii=False, indent=2)+'\n')
        (run/'client-home'/'.pi'/'agent'/'settings.json').write_text(
            json.dumps({'enableInstallTelemetry':False}, indent=2)+'\n')
    elif flavor == 'dsh':
        profile = run/'client-home'/'.dsh'/'profiles'/'headless'
        profile.mkdir(parents=True, exist_ok=True)
        (profile/'package.json').write_text(json.dumps({
            'name':'dsh-profile-headless', 'private':True, 'dependencies':{},
            'dsh':{'profile':{'bundles':['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-headless']}}}, indent=2)+'\n')
        (profile/'pnpm-workspace.yaml').write_text('packages:\n  - .\n\nnodeLinker: hoisted\nautoInstallPeers: false\n')
        mcp_args = json.dumps(['-B', package_mount+'/verified_benchmark_worker.py', '--family', 'forge',
                               '--data', '/data', '--output', '/app/artifacts', '--transport', 'mcp'])
        # Provider route on the task-scoped relay plus the default-model selection;
        # the PHMForge MCP worker is exposed through the stdio MCP client plugin.
        (profile/'cordis.patch.yml').write_text(
            '- id: llm-pi-ai\n'
            '  config:\n'
            '    providers:\n'
            '      relay:\n'
            f'        apiKeyEnv: {run_config.DSH_RELAY_KEY_ENV}\n'
            '        api: openai-responses\n'
            '        baseURL: http://127.0.0.1:47777/v1\n'
            f'        streamIdleTimeoutMs: {run_config.DSH_STREAM_IDLE_TIMEOUT_MS}\n'
            '        defaultContextWindow: 1048576\n'
            f'        defaultMaxTokens: {max_output_per_request}\n'
            '        models:\n'
            '          - id: deepseek-flash\n'
            '            name: DeepSeek Flash (task-scoped relay)\n'
            '- id: agent-default-model\n'
            '  config:\n'
            '    provider: relay\n'
            '    model: deepseek-flash\n'
            '- insert:\n'
            '    - id: phmforge\n'
            "      name: '@deepseek-ai/dsh-mcp-client'\n"
            '      config:\n'
            '        serverName: phmforge\n'
            '        transport: stdio\n'
            '        command: '+json.dumps(inner_python)+'\n'
            '        args: '+mcp_args+'\n'
            '        env:\n'
            '          PYTHONPATH: '+json.dumps(py_path)+'\n'
            '          PYTHONDONTWRITEBYTECODE: "1"\n'
            '          OMP_NUM_THREADS: "2"\n'
            '          OPENBLAS_NUM_THREADS: "1"\n'
            '          TMPDIR: /app/.runtime/tmp\n'
            '          MPLCONFIGDIR: /app/.runtime/mpl\n'
            '          XDG_CACHE_HOME: /app/.runtime/xdg\n')
    elif flavor == 'opencode':
        (run/'client-home'/'.config'/'opencode').mkdir(parents=True, exist_ok=True)
        for sub in ['.local/share', '.local/state', '.cache']:
            (run/'client-home'/sub).mkdir(parents=True, exist_ok=True)
        opencode_config = {
            '$schema':'https://opencode.ai/config.json',
            'autoupdate':False,
            'model':'relay/deepseek-flash',
            'permission':{'edit':'allow', 'bash':'allow', 'webfetch':'deny'},
            'provider':{'relay':{
                'npm':'@ai-sdk/openai',
                'options':{'baseURL':'http://127.0.0.1:47777/v1', 'apiKey':'task-scoped-relay'},
                'models':{'deepseek-flash':{'name':'DeepSeek Flash (task-scoped relay)'}}}},
            'mcp':{'phmforge':{
                'command':inner_python,
                'args':['-B', package_mount+'/verified_benchmark_worker.py', '--family', 'forge',
                        '--data', '/data', '--output', '/app/artifacts', '--transport', 'mcp'],
                'environment':{'PYTHONPATH':py_path, 'PYTHONDONTWRITEBYTECODE':'1',
                    'OMP_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'1',
                    'TMPDIR':'/app/.runtime/tmp', 'TMP':'/app/.runtime/tmp', 'TEMP':'/app/.runtime/tmp',
                    'MPLCONFIGDIR':'/app/.runtime/mpl', 'XDG_CACHE_HOME':'/app/.runtime/xdg'},
                'enabled':True}}}
        (run/'client-home'/'.config'/'opencode'/'opencode.jsonc').write_text(
            json.dumps(opencode_config, ensure_ascii=False, indent=2)+'\n')
    else:
        (run/'client-home/config.toml').write_text(config)
    args = [bwrap, '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-uts', '--unshare-net',
            '--die-with-parent', '--new-session', '--clearenv']
    mounted = set()
    def bind(path, target=None):
        path = Path(os.path.abspath(path)); resolved = path.resolve()
        target = str(target) if target is not None else str(path)
        if str(path) in mounted:
            return
        if resolved == Path('/') or root.is_relative_to(resolved) or resolved.is_relative_to(root):
            raise ValueError('Runtime bind would expose the evaluation data root')
        args.extend(['--ro-bind',str(path),target])
        mounted.add(str(path))
    for path in [Path(p) for p in ['/usr','/bin','/sbin','/lib','/lib64','/etc'] if Path(p).exists()]: bind(path)
    if not _context:
        for path in [Path(sys.prefix),Path(sys.base_prefix),*extra]: bind(path)
    cli_target = '/opt/opencode' if flavor == 'opencode' else '/opt/codex'
    args += ['--dir','/opt', '--dir','/home'] + ([] if flavor in ('opencode','pi','dsh') else ['--dir','/home/agent'])
    if flavor in ('pi','dsh'):
        marker = re.search(r'#\s*PHM node runtime:\s*(\S+)', cli.read_text())
        if not marker:
            raise ValueError(f'{flavor} wrapper must declare its node runtime in a "# PHM node runtime:" comment')
        node_dist = Path(marker.group(1))
        if not (node_dist/'bin'/'node').is_file():
            raise FileNotFoundError(f'Node runtime for {flavor} not found at {node_dist}')
        bind(node_dist, '/opt/node24')
        bind(cli_root, '/opt/agent-cli')
    else:
        args += ['--ro-bind',str(cli),cli_target]
    args += ['--ro-bind',str(tools),package_mount,
        '--ro-bind',str(socket_path),'/model_gateway.sock',
        '--bind',str(ws),'/app']
    if _context:
        for source, target in _context['mounts']:
            args += ['--ro-bind',str(source),target]
    else:
        args += ['--ro-bind',str(ws/'data'),'/app/data', '--ro-bind',str(ws/'data'),'/data']
    args += ['--bind',str(run/'client-home'),
        '/home/agent/.codex' if flavor == 'codex' else '/home/agent',
        '--proc','/proc', '--dev','/dev', '--chdir','/app', '--remount-ro','/']
    env = {'HOME':'/home/agent', 'PATH':str(Path(inner_python).parent)+':/usr/bin:/bin', 'PYTHONPATH':py_path,
        'PYTHONDONTWRITEBYTECODE':'1', 'TMPDIR':'/app/.runtime/tmp', 'TMP':'/app/.runtime/tmp',
        'TEMP':'/app/.runtime/tmp', 'MPLCONFIGDIR':'/app/.runtime/mpl', 'XDG_CACHE_HOME':'/app/.runtime/xdg',
        'OMP_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'2'}
    if flavor in ('opencode','pi'):
        env.update({'XDG_CONFIG_HOME':'/home/agent/.config', 'XDG_DATA_HOME':'/home/agent/.local/share',
                    'XDG_CACHE_HOME':'/home/agent/.cache', 'XDG_STATE_HOME':'/home/agent/.local/state'})
    if flavor == 'pi':
        env.update({'PI_OFFLINE':'1', 'PI_SKIP_VERSION_CHECK':'1', 'PI_TELEMETRY':'0'})
    if flavor == 'dsh':
        env.update({'DSH_HOME':'/home/agent/.dsh', run_config.DSH_RELAY_KEY_ENV:'task-scoped-relay',
                    'DSH_TELEMETRY_DISABLED':'1'})
    for k,v in env.items(): args += ['--setenv',k,v]
    # dsh: the agent already runs inside the bwrap confinement, so its own bash
    # sandbox is redundant -- and unavailable: workspace-write needs bwrap or
    # Landlock in a nested user namespace, finds neither, and refuses 90% of
    # shell calls. danger-full-access is the preset bundling no nested sandbox
    # with approval never; the outer namespace remains the only confinement.
    agent_command = (['/opt/agent-cli/run','--profile','headless','--permission-mode','danger-full-access',
                      '--approval-policy','never','--json','-'] if flavor == 'dsh' else
                     ['/opt/agent-cli/run','-p','--mode','json','--provider','relay',
                      '--model','relay/deepseek-flash', prompt] if flavor == 'pi' else
                     (['/opt/opencode','run','--auto','--pure','--format','json',
                       '-m','relay/deepseek-flash', prompt] if flavor == 'opencode' else
                      ['/opt/codex','exec','--disable','apps','--ephemeral','--skip-git-repo-check','--json',
                       '-m','deepseek-flash','-C','/app','-o','/app/last_message.txt','-']))
    args += [inner_python,'-B',package_mount+'/phmforge_bench/gateway.py','relay','--socket','/model_gateway.sock','--port','47777','--',
             *agent_command]
    write_json(run/'ISOLATION.json', {'arguments':args, 'agent_environment':env, 'credential_in_agent':False})
    gateway_env = {k:v for k,v in os.environ.items() if k in ['PATH','DEEPSEEK_API_KEY','TMPDIR','TMP','TEMP','MPLCONFIGDIR','XDG_CACHE_HOME']}
    gateway_process = None
    started = time.monotonic()
    try:
        with (run/'logs/gateway_stdout.log').open('w') as gout, (run/'logs/gateway_stderr.log').open('w') as gerr:
            gateway_process = subprocess.Popen([str(python),'-B',str(gateway),'serve','--run',str(run)],
                                               stdout=gout, stderr=gerr, env=gateway_env)
            deadline = time.monotonic()+20
            while not socket_path.exists():
                if gateway_process.poll() is not None: raise RuntimeError('Model gateway exited before readiness; inspect gateway logs')
                if time.monotonic()>=deadline: raise TimeoutError('Model gateway readiness timed out')
                time.sleep(.1)
            with (run/'logs/agent_events.jsonl').open('w') as out, (run/'logs/agent_stderr.log').open('w') as err:
                stdin = subprocess.DEVNULL if flavor in ('opencode','pi') else subprocess.PIPE
                agent_proc = subprocess.Popen(args, stdin=stdin, stdout=out, stderr=err)
                if stdin is subprocess.PIPE:
                    agent_proc.stdin.write(prompt.encode()); agent_proc.stdin.close()
                budget_start = time.monotonic()
                credited_wait = 0.0
                while agent_proc.poll() is None:
                    time.sleep(run_config.BUDGET_POLL_SECONDS)
                    if ignore_response_delay:
                        sample = _credited_wait_seconds(run)
                        if sample is not None:
                            credited_wait = sample
                    if time.monotonic()-budget_start-credited_wait > timeout:
                        agent_proc.kill(); agent_proc.wait()
                        raise subprocess.TimeoutExpired(args, timeout)
            if agent_proc.returncode:
                raise RuntimeError(f'Coding agent exited with status {agent_proc.returncode}; inspect agent logs')
            state = json.loads((run/'model_gateway/agent/status.json').read_text())
            if not state['requests'] or not state['returned_model_ids']:
                raise RuntimeError('No completed model response was recorded; agent run is not valid')
            scored = _context['evaluate'](ws, run/'evaluation') if _context else evaluate(root, ws/'submission', run/'evaluation', timeout=run_config.SCORE_TIMEOUT)
            report = {'status':'completed','task_id':meta['task_id'], 'smoke_mode':smoke, 'starter_training':starter,
                'score':scored,'agent_elapsed_seconds':time.monotonic()-started,
                'excluded_response_wait_seconds':round(credited_wait,1) if ignore_response_delay else 0.0,
                'returned_models_and_usage':'model_gateway/agent/status.json'}
            write_json(run/'RUN.json',report)
            return report
    except Exception as exc:
        write_json(run/'RUN.json',{'status':'failed','task_id':meta['task_id'],
            'error_type':type(exc).__name__,'error':str(exc),'elapsed_seconds':time.monotonic()-started})
        raise
    finally:
        if gateway_process is not None:
            (run/'MODEL_GATEWAY_STOP').touch()
            try: gateway_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                gateway_process.terminate()
                try: gateway_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    gateway_process.kill(); gateway_process.wait()
                write_json(run/'logs/gateway_cleanup.json',{'forced_stop':True,'note':'Inspect receipts for any incomplete request'})
