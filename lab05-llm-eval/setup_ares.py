import os
import time
from pathlib import Path
from shlex import quote

import paramiko

HOST = "ares.cyfronet.pl"
USERNAME = "plglkwinta"
LOCAL_PORT = 8000
LOCAL_DIR = Path(__file__).resolve().parent
REMOTE_DIR = "${PLG_GROUPS_STORAGE:?}/plggcompling/$USER/lab05-llm-eval"


def run(ssh, command):
    _, stdout, stderr = ssh.exec_command(f"bash -lc {quote(command)}")
    output = stdout.read().decode().strip()
    if stdout.channel.recv_exit_status() != 0:
        raise RuntimeError(stderr.read().decode().strip() or command)
    return output


def upload_scripts(ssh):
    output = run(ssh, f'mkdir -p -m 700 "{REMOTE_DIR}" && realpath "{REMOTE_DIR}"')
    directory = output.splitlines()[-1]

    with ssh.open_sftp() as sftp:
        for name in ("run_ollama.sh", "run_ollama.py"):
            sftp.put(str(LOCAL_DIR / name), f"{directory}/{name}")

    run(ssh, f"cd {quote(directory)} && chmod +x run_ollama.sh && chmod +x run_ollama.py")
    return directory


def ensure_job(ssh, directory):
    jobs = run(ssh, 'squeue -u "$USER" -n ollama -h -o "%i|%T|%N|%Z"')
    for line in jobs.splitlines():
        if line.endswith(f"|{directory}"):
            job_id, state, node, _ = line.split("|")
            print(f"Slurm job {job_id} {state} {node}".strip())
            return int(job_id)

    result = run(ssh, f"cd {quote(directory)} && sbatch --parsable run_ollama.sh")
    job_id = int(result.splitlines()[-1].split(";")[0])
    print(f"Submitted Slurm job {job_id}")
    return job_id


def ensure_tmux(ssh, directory, job_id):
    run(
        ssh,
        "tmux has-session -t =llm 2>/dev/null || "
        f"tmux new-session -d -s llm -c {quote(directory)}",
    )
    window = f"ollama-{job_id}"
    windows = run(ssh, "tmux list-windows -t =llm -F '#{window_name}'")
    if window not in windows.splitlines():
        run(
            ssh,
            f"tmux new-window -t =llm: -n {window} -c {quote(directory)} "
            f"'tail -n 50 -F {window}.log'",
        )
    print(f"ssh -t {USERNAME}@{HOST} tmux attach -t llm:{window}")


def wait_for_ollama(ssh, directory, job_id):
    log = f"{directory}/ollama-{job_id}.log"
    print(f"Waiting for Ollama (job {job_id}, log {log})...", flush=True)
    while True:
        state = run(ssh, f'squeue -h -j {job_id} -o "%T"')
        if not state or state == "COMPLETING":
            raise RuntimeError(f"Job {job_id} ended before Ollama was ready. Check {log}")

        if state == "RUNNING":
            # Another job on the same node could already be serving /api/tags.
            startup = run(
                ssh,
                f"grep -m2 -E '^OLLAMA_HOST=|Listening on |bind: address already in use' "
                f"{quote(log)} 2>/dev/null || true",
            )
            host, _, status = startup.partition("\n")
            address = host.removeprefix("OLLAMA_HOST=")
            port = address.rsplit(":", 1)[-1]
            if "bind: address already in use" in status:
                raise RuntimeError(f"Port already in use on {address}. Check {log}")
            if host.startswith("OLLAMA_HOST=") and "Listening on " in status and f":{port} " in status:
                url = quote(f"http://{address}/api/tags")
                ready = run(ssh, f"curl -fs --noproxy '*' --max-time 5 -o /dev/null {url} && echo ready || true")
                if ready == "ready":
                    return address
        time.sleep(15)


def open_tunnel(address):
    forward = f"127.0.0.1:{LOCAL_PORT}:{address}"
    print(f"Forwarding http://127.0.0.1:{LOCAL_PORT} to {address} (Ctrl+C to stop)", flush=True)
    os.execvp("ssh", [
        "ssh", "-N", "-o", "ExitOnForwardFailure=yes",
        "-L", forward, f"{USERNAME}@{HOST}",
    ])


def main():
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys()
        ssh.connect(HOST, username=USERNAME)

        directory = upload_scripts(ssh)
        job_id = ensure_job(ssh, directory)
        ensure_tmux(ssh, directory, job_id)
        address = wait_for_ollama(ssh, directory, job_id)

    open_tunnel(address)


if __name__ == "__main__":
    main()
