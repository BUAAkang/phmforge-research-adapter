import hashlib, json, os, uuid
from pathlib import Path
ASSETS=Path(os.environ["PHMFORGE_EPISODE_ASSETS"])
NATIVE=ASSETS/"upstream"
DESIGN=ASSETS/"trend"
def read(path):
    return json.loads(Path(path).read_bytes())

def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex+".new")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def append(path,value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
