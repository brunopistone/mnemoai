"""Read-only verification of identifiable Git pushes and GitHub pull requests."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from mnemoai.utils.shell_syntax import simple_command_tokens


def _read(cwd, *command):
    result = subprocess.run(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=12,
        check=True,
        env={
            **os.environ,
            "GH_PROMPT_DISABLED": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_NO_LAZY_FETCH": "1",
        },
    )
    return result.stdout.strip()


def _push_url(cwd, remote):
    urls = _read(
        cwd, "git", "remote", "get-url", "--push", "--all", remote
    ).splitlines()
    if len(urls) != 1:
        raise ValueError("The remote has multiple push destinations")
    return urls[0]


def _revision(cwd, ref):
    oid = _read(
        cwd, "git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"
    )
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
        raise ValueError("Invalid commit")
    return oid


def _push(cwd, args):
    refs = [arg for arg in args if arg not in ("-u", "--set-upstream")]
    if len(refs) != 2 or any(arg.startswith("-") for arg in refs):
        return None
    remote, refspec = refs
    source, separator, destination = refspec.partition(":")
    if not source or source.startswith("+") or "*" in refspec:
        return None
    if not separator:
        destination = _read(cwd, "git", "rev-parse", "--symbolic-full-name", source)
        if not destination.startswith("refs/"):
            return None
    if not destination:
        return None
    if not destination.startswith("refs/"):
        destination = "refs/heads/" + destination
    _read(cwd, "git", "check-ref-format", destination)
    url = _push_url(cwd, remote)
    return {
        "kind": "push",
        "cwd": cwd,
        "remote": remote,
        "destination": destination,
        "url_digest": hashlib.sha256(url.encode()).hexdigest(),
        "oid": _revision(cwd, source),
    }


def _pull_request(cwd, args):
    options = {}
    names = {
        "-R": "repo",
        "--repo": "repo",
        "-H": "head",
        "--head": "head",
        "-B": "base",
        "--base": "base",
        "-t": "title",
        "--title": "title",
        "-b": "body",
        "--body": "body",
        "-F": "file",
        "--body-file": "file",
    }
    it = iter(args)
    for flag in it:
        if flag in ("--draft", "--fill", "--fill-first", "--fill-verbose"):
            continue
        key, equals, value = flag.partition("=")
        if key not in names:
            return None
        options[names[key]] = value if equals else next(it)
    repo = options.get("repo")
    selector = [repo] if repo else []
    target = json.loads(
        _read(
            cwd,
            "gh",
            "repo",
            "view",
            *selector,
            "--json",
            "url,nameWithOwner,defaultBranchRef",
        )
    )
    branch = options.get("head") or _read(cwd, "git", "symbolic-ref", "--short", "HEAD")
    owner, sep, head = branch.partition(":")
    if not sep:
        head, owner = branch, target["nameWithOwner"].split("/")[0]
    base = options.get("base") or target["defaultBranchRef"]["name"]
    return {
        "kind": "pull_request",
        "cwd": cwd,
        "repo": target["url"],
        "head": head,
        "owner": owner,
        "base": base,
        "title": options.get("title"),
        "oid": _revision(cwd, "refs/heads/" + head),
    }


def intent(tool, args, cwd):
    if tool not in ("execute_bash", "git_safe"):
        return None
    tokens = simple_command_tokens(args.get("command", ""))
    if tool == "git_safe" and tokens[:1] != ["git"]:
        tokens.insert(0, "git")
    cwd = str(Path(cwd or Path.cwd()).resolve())
    try:
        if tokens[:2] == ["git", "push"]:
            return _push(cwd, tokens[2:])
        if tokens[:3] == ["gh", "pr", "create"]:
            return _pull_request(cwd, tokens[3:])
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        StopIteration,
        subprocess.SubprocessError,
    ):
        pass
    return None


def verify(entry):
    cwd = entry["cwd"]
    try:
        if entry["kind"] == "push":
            url = _push_url(cwd, entry["remote"])
            if hashlib.sha256(url.encode()).hexdigest() != entry["url_digest"]:
                return None
            result = _read(
                cwd,
                "git",
                "-c",
                "protocol.allow=never",
                "-c",
                "protocol.https.allow=always",
                "-c",
                "protocol.ssh.allow=always",
                "-c",
                "protocol.file.allow=always",
                "ls-remote",
                "--refs",
                "--",
                url,
                entry["destination"],
            )
            if result.split() == [entry["oid"], entry["destination"]]:
                return f"Verified {entry['remote']} {entry['destination']} at {entry['oid']}."
        if entry["kind"] == "pull_request":
            matches = json.loads(
                _read(
                    cwd,
                    "gh",
                    "pr",
                    "list",
                    "--repo",
                    entry["repo"],
                    "--state",
                    "open",
                    "--head",
                    entry["head"],
                    "--base",
                    entry["base"],
                    "--limit",
                    "5",
                    "--json",
                    "headRefOid,headRepositoryOwner,title,url",
                )
            )
            found = [
                r["url"]
                for r in matches
                if r["headRefOid"] == entry["oid"]
                and r["headRepositoryOwner"]["login"].casefold()
                == entry["owner"].casefold()
                and (entry["title"] is None or r["title"] == entry["title"])
            ]
            if len(found) == 1:
                return "Verified existing pull request: " + found[0]
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    return None
