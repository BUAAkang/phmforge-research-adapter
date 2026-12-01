# 共享服务器上的语言模型

服务管理员给每位合作者签发一个独立 Bearer key。客户端不需要显卡或本地模型。请向管理员取得服务地址、精确模型 ID、自己的密钥文件，以及服务使用私有证书时的 CA 文件。

| 路由 | 行为 |
| --- | --- |
| `GET /v1/models` | 校验凭证后查询实际在线的模型 |
| `POST /v1/chat/completions` | 普通文本、流式 SSE 和客户端自行执行的 function tool calls |
| 401 / 429 / 503 | 凭证无效 / 槽位已满可稍后重试 / 目录中的模型离线 |

## 从另一台机器调用

已有受信 HTTPS 入口时，直接使用管理员提供的 `https://HOST:PORT/v1`。若该端口受防火墙限制，具有主机 SSH 访问权限的合作者可通过正常的 SSH 登录转发，保留 Bearer 校验。以下命令使用本机 `48544`，服务端 HTTPS 监听 `48443`。本机回环地址须列在服务端证书 SAN 中。

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:48544:127.0.0.1:48443 your-login@your-server
```

SSH 使用每位同学自己的登录账号，推理接口使用维护者单独签发的 key。保持转发窗口开启后，在另一终端调用。以下 Python 客户端仅依赖标准库。

```bash
export PHMFORGE_BASE_URL=https://127.0.0.1:48544/v1
export PHMFORGE_MODEL=Qwen3.5-4B-Q8_0-local
python3 src/phmforge_bench/model_api.py infer \
  --base-url "$PHMFORGE_BASE_URL" --model "$PHMFORGE_MODEL" \
  --ca /private/ca.pem --key-file /private/inference.key --prompt '只回答数字。12 加 7 等于几？'
```

安装 OpenAI Python SDK 的客户端也能使用同一接口。

```python
import os, ssl
from pathlib import Path
from openai import OpenAI, DefaultHttpxClient

tls = ssl.create_default_context(cafile="/private/ca.pem")
with DefaultHttpxClient(verify=tls, trust_env=False, timeout=600) as transport:
    client = OpenAI(base_url=os.environ["PHMFORGE_BASE_URL"],
                    api_key=Path("/private/inference.key").read_text().strip(),
                    http_client=transport)
    print([m.id for m in client.models.list().data])
    for event in client.chat.completions.create(
        model=os.environ["PHMFORGE_MODEL"], messages=[{"role": "user", "content": "Reply with OK"}],
        max_tokens=256, stream=True,
    ):
        if event.choices:
            print(event.choices[0].delta.content or "", end="")
```

## 在自己的服务器部署

先在服务器回环地址启动一个 OpenAI Chat Completions 兼容模型。以下示例使用 `127.0.0.1:48424`，应换成实际后端地址。网关只转发模型目录和聊天请求，工具由调用方本地执行。安装服务所需的 Python 依赖后可以直接从仓库启动。

```bash
python3 -m pip install 'uvicorn==0.54.0' 'starlette==1.9.0' 'httpx==0.28.1'
umask 077
mkdir -p "$HOME/.config/phmforge-model/clients" "$HOME/.local/share/phmforge-client"
python3 src/phmforge_bench/model_api.py issue \
  --keys-dir "$HOME/.config/phmforge-model/clients" --client colleague01 \
  --output "$HOME/.local/share/phmforge-client/colleague01.key"
python3 src/phmforge_bench/model_api.py serve \
  --upstream http://127.0.0.1:48424 --model Qwen3.5-4B-Q8_0-local \
  --keys-dir "$HOME/.config/phmforge-model/clients" --host 0.0.0.0 --port 48443 \
  --cert /private/server-chain.pem --tls-key /private/server-key.pem
```

使用主机管理方允许的 HTTPS 入口与域名证书。仅经 SSH 提供服务时也可将网关绑定到 `127.0.0.1`。签发命令创建 0600 的明文交付文件和独立的 SHA-256 记录。客户端只需自己的 key 和公开 CA。证书私钥、CA 私钥与客户端凭证由各自的持有者保管。

```bash
python3 src/phmforge_bench/model_api.py revoke \
  --keys-dir "$HOME/.config/phmforge-model/clients" --client colleague01
```

撤销对网关的后续请求立即生效。多用户服务器上，现有原始模型端口有独立的访问策略。仅绑定回环地址仍允许有本机访问权限的进程连接，网关签发的 key 只控制网关。默认最多 4 个同时生成的请求、每请求最多 8192 个输出 token、请求正文上限 2 MiB。可在服务启动时设置 `--max-active` 和 `--max-output`。客户端提交的凭证只用于网关校验，后端收到固定的聊天请求。
