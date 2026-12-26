"""Git safety tool with protection against dangerous operations.

This tool wraps git commands with safety checks to prevent:
- Force pushes to protected branches (main, master)
- Hard resets that lose uncommitted changes
- Amending commits that have been pushed
- Skipping hooks without explicit permission
- Other destructive operations
"""

import json
import re
import shlex
import subprocess

from mcp.server.fastmcp import FastMCP

from mnemoai.server.tools.shell.shell_state import current_cwd

# Protected branches that should never receive force pushes
PROTECTED_BRANCHES = ["main", "master", "develop", "production", "release"]


def _run_git(*args, **kwargs):
    kwargs.setdefault("cwd", current_cwd())
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.run(*args, **kwargs)

# Git options that are refused outright, because they make git run arbitrary
# programs and therefore route around every pattern check below:
#   -c / --config-env  -> core.pager=, alias.x=!sh, core.fsmonitor=, core.sshCommand=
#   --exec-path        -> makes git load its subcommand binaries from elsewhere
#   --upload-pack / --receive-pack / --exec -> run a command on the remote side
# -C / --git-dir / --work-tree / --namespace are refused too: they retarget the
# repository, so a "safe" command silently operates outside the user's cwd.
_REFUSED_LEADING_OPTIONS = (
    "-c",
    "-C",
    "--config-env",
    "--exec-path",
    "--git-dir",
    "--work-tree",
    "--namespace",
    "--super-prefix",
)
_REFUSED_ANY_POSITION_OPTIONS = (
    "--upload-pack",
    "--receive-pack",
    "--exec",
)

# Dangerous command patterns
DANGEROUS_PATTERNS = [
    # Force push patterns
    (
        r"push\s+.*--force(?!-with-lease)",
        "force_push",
        "Force push can overwrite remote history. Use --force-with-lease instead for safer force pushes.",
    ),
    (
        r"push\s+.*-f(?!\w)",
        "force_push",
        "Force push (-f) can overwrite remote history. Use --force-with-lease instead.",
    ),
    # Hard reset patterns
    (
        r"reset\s+--hard",
        "hard_reset",
        "Hard reset will discard all uncommitted changes permanently.",
    ),
    # Clean patterns
    (
        r"clean\s+.*-f",
        "clean_force",
        "git clean -f will permanently delete untracked files.",
    ),
    (
        r"clean\s+.*-d.*-f|clean\s+.*-f.*-d",
        "clean_force_dirs",
        "git clean -fd will permanently delete untracked files AND directories.",
    ),
    # Branch deletion
    (
        # -D (force delete) is case-sensitive: lowercase -d only deletes merged
        # branches and is safe, so scope the flag off with (?-i:...).
        r"branch\s+.*(?-i:-D)",
        "force_delete_branch",
        "Force delete (-D) will delete the branch even if not fully merged.",
    ),
    (r"push\s+.*:\s*\w+", "delete_remote_branch", "This will delete a remote branch."),
    # Rebase on public branches
    (
        r"rebase\s+.*(?:main|master|develop)",
        "rebase_public",
        "Rebasing onto public branches can cause issues for collaborators.",
    ),
    # Checkout with force
    (
        r"checkout\s+.*-f",
        "force_checkout",
        "Force checkout will discard local changes.",
    ),
    # Skip hooks
    (
        r"commit\s+.*--no-verify",
        "skip_hooks",
        "Skipping pre-commit hooks may bypass important checks.",
    ),
    (
        r"push\s+.*--no-verify",
        "skip_push_hooks",
        "Skipping push hooks may bypass important checks.",
    ),
    # Amend
    (
        r"commit\s+.*--amend",
        "amend",
        "Amending commits that have been pushed requires force push.",
    ),
]

# Commands that are always blocked
BLOCKED_COMMANDS = [
    (
        r"push\s+(-f|--force)\s+(origin\s+)?(main|master)\b",
        "Force push to main/master is blocked. This is almost never what you want.",
    ),
    (
        r"push\s+(origin\s+)?(main|master)\s+(-f|--force)",
        "Force push to main/master is blocked. This is almost never what you want.",
    ),
]

# Options whose value is arbitrary text rather than another flag. The value is
# excluded from the danger scan: a commit message that merely NAMES a dangerous
# operation (`-m "revert the reset --hard"`) is not that operation.
_VALUE_OPTIONS = (
    "-m",
    "--message",
    "-F",
    "--file",
    "-C",
    "--reuse-message",
    "--reedit-message",
    "--author",
    "--date",
    "-t",
    "--template",
    "--fixup",
    "--squash",
)
# Short forms of the above that can carry their value attached (`-m'msg'` arrives
# from shlex as one token, `-mmsg`).
_ATTACHED_VALUE_OPTIONS = ("-m", "-F", "-C", "-t")


def build_git_argv(command: str) -> tuple[list[str], str]:
    """Split a git command string into argv, or explain why it was refused.

    Uses ``shlex`` (POSIX quoting) rather than ``str.split()`` so quoted
    arguments survive: ``commit -m 'Add feature'`` must reach git as ONE ``-m``
    value, not two tokens. Also refuses the option families that turn git into
    an arbitrary-command runner (see ``_REFUSED_*_OPTIONS``) — those bypass the
    pattern checks entirely, so they are rejected before anything runs.

    Args:
        command: The git command WITHOUT the leading ``git`` (already stripped).

    Returns:
        ``(argv, "")`` on success, or ``([], reason)`` when refused. ``argv``
        includes the leading ``"git"``.
    """
    try:
        tokens = shlex.split(command)
    except ValueError as e:
        # Unbalanced quote: splitting it any other way would silently run a
        # different command than the caller wrote.
        return [], f"Could not parse the command ({e}). Check the quoting."

    if not tokens:
        return [], "No git command provided"

    for token in tokens:
        option = token.split("=", 1)[0]
        if option in _REFUSED_ANY_POSITION_OPTIONS:
            return [], (
                f"The {option} option is refused: it makes git execute an "
                "arbitrary command."
            )

    # Everything before the subcommand is a git-level option. None of them are
    # needed here, and the dangerous ones are exactly the ones that hide intent.
    for token in tokens:
        if not token.startswith("-"):
            break
        option = token.split("=", 1)[0]
        if option in _REFUSED_LEADING_OPTIONS:
            return [], (
                f"The git-level option {option} is refused: it can redirect git "
                "to another repository or make it run an arbitrary command. "
                "Drop it, or use execute_bash if you genuinely need it."
            )
        return [], (
            f"Unexpected git-level option {option} before the subcommand. "
            "Pass the subcommand first (e.g. \"status\", \"commit -m 'msg'\")."
        )

    return ["git"] + tokens, ""


def build_scan_string(command: str) -> str:
    """Normalize a git command into the string the danger patterns run against.

    The patterns must see exactly what *git* will see. Scanning the raw string
    let quoting hide a flag: ``push origin main --for"ce"`` reaches git as
    ``--force`` but matched no pattern, so a force push ran unwarned. Tokenizing
    with ``shlex`` (the same splitter :func:`build_git_argv` uses to execute)
    closes that gap, and dropping text-carrying option values closes the
    symmetric false positive.

    Falls back to the raw string when the command can't be tokenized — that call
    is refused by :func:`build_git_argv` anyway, but a check is better than none.
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return command.strip()

    parts: list[str] = []
    skip_value = False
    for token in tokens:
        if skip_value:
            skip_value = False
            continue
        if token in _VALUE_OPTIONS:
            parts.append(token)
            skip_value = True
            continue
        if token.startswith("--") and "=" in token:
            name = token.split("=", 1)[0]
            parts.append(name if name in _VALUE_OPTIONS else token)
            continue
        attached = next(
            (
                flag
                for flag in _ATTACHED_VALUE_OPTIONS
                if not token.startswith("--")
                and token.startswith(flag)
                and len(token) > len(flag)
            ),
            None,
        )
        parts.append(attached or token)
    return " ".join(parts)


def check_dangerous_command(command: str) -> dict:
    """Check if a git command is dangerous and return details."""
    # Match against the argv-normalized command (see build_scan_string) with
    # IGNORECASE so keywords are case-insensitive, while patterns can still opt
    # into case-sensitivity for flags like -D vs -d via an inline (?-i:...) scope.
    command_stripped = build_scan_string(command)
    try:
        tokens = shlex.split(command_stripped)
    except ValueError:
        tokens = []
    if tokens and tokens[0].lower() == "push":
        forced = any(
            token in ("-f", "--force") or token.startswith("--force-with-lease")
            for token in tokens[1:]
        )
        for token in tokens[1:]:
            if token.startswith("-"):
                continue
            destination = token.lstrip("+").rsplit(":", 1)[-1]
            destination = destination.removeprefix("refs/heads/")
            if destination in ("main", "master") and (forced or token.startswith("+")):
                return {
                    "blocked": True,
                    "reason": "Force push to main/master is blocked.",
                    "command": command,
                }

    # Check for completely blocked commands
    for pattern, message in BLOCKED_COMMANDS:
        if re.search(pattern, command_stripped, re.IGNORECASE):
            return {"blocked": True, "reason": message, "command": command}

    # Check for dangerous patterns that need warnings
    warnings = []
    if tokens:
        verb, args = tokens[0].lower(), tokens[1:]
        if (verb == "restore" and ("--staged" not in args or "--worktree" in args or "-W" in args)) or (
            verb == "checkout" and "--" in args
        ):
            warnings.append({
                "type": "discard_worktree", "message": "This can discard uncommitted file contents.",
            })
        if verb == "push":
            if any(arg.startswith("--force-with-lease") for arg in args):
                warnings.append({
                    "type": "force_with_lease",
                    "message": "A lease checks remote movement; this still rewrites remote history.",
                })
            if "--delete" in args or "-d" in args:
                warnings.append({"type": "delete_remote_branch", "message": "This deletes remote refs."})
            if any(arg.startswith("+") for arg in args) or "--mirror" in args:
                warnings.append({"type": "force_push", "message": "This can overwrite remote history."})
    if tokens and tokens[0].lower() == "reset" and "--hard" in tokens[1:]:
        warnings.append({
            "type": "hard_reset",
            "message": "Hard reset will discard all uncommitted changes permanently.",
        })
    for pattern, danger_type, message in DANGEROUS_PATTERNS:
        if re.search(pattern, command_stripped, re.IGNORECASE):
            if not any(w["type"] == danger_type for w in warnings):
                warnings.append({"type": danger_type, "message": message})

    if warnings:
        return {
            "blocked": False,
            "dangerous": True,
            "warnings": warnings,
            "command": command,
        }

    return {"blocked": False, "dangerous": False, "command": command}


def check_push_destination(argv, cwd):
    """Resolve implicit force-push destinations locally; never probe by pushing."""
    if argv[1:2] != ["push"]:
        return ""
    args = argv[2:]
    forced = any(
        arg in ("-f", "--force", "--mirror") or arg.startswith(("--force-with-lease", "+"))
        for arg in args
    )
    if forced and ("--all" in args or "--mirror" in args):
        return "A force push of all refs may overwrite main/master; specify an unprotected destination."
    positional = []
    skip = False
    remote_override = None
    repo_value = False
    for arg in args:
        if repo_value:
            remote_override, repo_value = arg, False
        elif arg.startswith("--repo="):
            remote_override = arg.split("=", 1)[1]
        elif skip:
            skip = False
        elif arg in ("-o", "--push-option", "--repo"):
            if arg == "--repo":
                repo_value = True
            else:
                skip = True
        elif not arg.startswith("-"):
            positional.append(arg)
    # Remote + explicit non-HEAD refspecs were checked by the pure classifier.
    refs = positional if remote_override is not None else positional[1:]
    if refs and all(ref.lstrip("+") != "HEAD" and "*" not in ref and ref != ":" for ref in refs):
        return ""

    def read(*command):
        result = _run_git(
            ["git", *command], cwd=cwd, capture_output=True, text=True, timeout=10,
            stdin=subprocess.DEVNULL,
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    try:
        branch = read("symbolic-ref", "--short", "HEAD")
        remote = remote_override or (positional[0] if positional else (
            read("config", "--get", f"branch.{branch}.pushRemote")
            or read("config", "--get", "remote.pushDefault")
            or read("config", "--get", f"branch.{branch}.remote") or "origin"
        ))
        if read("config", "--get", f"remote.{remote}.mirror").lower() in {"true", "yes", "1", "on"}:
            return "A configured mirror push may overwrite main/master; use a non-mirror remote."
        if "--all" in args and not forced:
            return ""  # --all replaces configured refspecs; it does not force updates
        if refs:
            destinations = [branch if ref.lstrip("+") == "HEAD" else ref for ref in refs]
        else:
            configured = read("config", "--get-all", f"remote.{remote}.push")
            if configured:
                destinations = configured.splitlines()
            else:
                mode = read("config", "--get", "push.default") or "simple"
                if mode in ("current", "simple"):
                    destinations = [branch]
                elif mode == "upstream":
                    destinations = [read("config", "--get", f"branch.{branch}.merge")]
                elif mode == "nothing":
                    return ""  # Git refuses this command itself
                else:
                    destinations = ["*"]  # matching/all refs cannot be proved unprotected
        for ref in destinations:
            if not forced and not ref.startswith("+"):
                continue
            dest = ref.lstrip("+").rsplit(":", 1)[-1].removeprefix("refs/heads/")
            if not dest or "*" in dest or dest == ":":
                return "Cannot prove the force-push destination is unprotected; specify an explicit refspec."
            if dest in ("main", "master"):
                return "Force push to main/master is blocked (resolved from repository configuration)."
    except (OSError, subprocess.SubprocessError):
        return "Cannot resolve the force-push destination; specify an explicit unprotected refspec."
    return ""


def get_current_branch() -> str | None:
    """Get the current git branch name."""
    try:
        result = _run_git(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def is_branch_pushed() -> bool:
    """Check if current branch has been pushed to remote."""
    try:
        result = _run_git(
            ["git", "status", "-sb"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            # If output contains "ahead", branch has unpushed commits
            # If it doesn't mention origin, branch might not be tracking
            return "ahead" not in result.stdout and "origin" in result.stdout
    except Exception:
        pass
    return True  # Assume pushed if we can't determine


def get_last_commit_author() -> str | None:
    """Get the author name and email of the last commit."""
    try:
        result = _run_git(
            ["git", "log", "-1", "--format=%an %ae"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def check_amend_safety() -> dict:
    """Check if amending the last commit is safe."""
    branch = get_current_branch()
    is_pushed = is_branch_pushed()
    author = get_last_commit_author()

    issues = []

    if branch in PROTECTED_BRANCHES:
        issues.append(f"You're on protected branch '{branch}'. Amending here is risky.")

    if is_pushed:
        issues.append(
            "The last commit appears to have been pushed. Amending will require force push."
        )

    return {
        "safe": len(issues) == 0,
        "branch": branch,
        "is_pushed": is_pushed,
        "author": author,
        "issues": issues,
    }


def register_git_safety_tools(mcp: FastMCP) -> None:
    """Register git safety tools.

    Args:
        mcp: FastMCP server instance to register tools with
    """

    @mcp.tool()
    def git_safe(
        command: str, allow_dangerous: bool = False, reason: str = ""
    ) -> str:
        """Execute git commands with safety checks.

        This tool wraps git commands with safety validations to prevent
        accidental data loss or repository corruption.

        ALWAYS use this (or git_status_safe / git_commit_safe) for git operations
        instead of running git through execute_bash.

        CONFIRMATION FLOW: If a call returns requires_confirmation=True, do not
        retry blindly — explain the risk to the user, get their approval, then
        call again with allow_dangerous=True and reason="user confirmed". Note
        that force-push to main/master is blocked outright and cannot be
        overridden here.

        Args:
            command: The git command to execute (without 'git' prefix)
                     Example: "status", "commit -m 'message'", "push origin main"
            allow_dangerous: Set to True to allow dangerous operations (requires reason)
            reason: Required explanation when allow_dangerous=True

        Returns:
            JSON string with command output or safety warnings

        Safety Features:
            - Blocks force push to main/master
            - Warns about hard resets, force operations
            - Checks amend safety (is commit pushed?)
            - Warns about skipping hooks
            - Validates destructive operations

        Examples:
            git_safe(command="status")
            git_safe(command="commit -m 'Add feature'")
            git_safe(command="push origin feature-branch")
            git_safe(command="reset --hard HEAD~1", allow_dangerous=True, reason="Discarding failed experiment")
        """
        # Validate command
        if not command or not command.strip():
            return json.dumps({"error": True, "message": "No git command provided"})

        command = command.strip()

        # Remove 'git' prefix if user included it
        if command.lower().startswith("git "):
            command = command[4:].strip()

        # Parse to argv up front: a command that can't be parsed safely (bad
        # quoting) or that carries an option-injection vector never runs.
        argv, refusal = build_git_argv(command)
        if refusal:
            return json.dumps(
                {
                    "error": True,
                    "blocked": True,
                    "message": refusal,
                    "command": f"git {command}",
                },
                indent=2,
            )

        # Check for dangerous commands
        safety_check = check_dangerous_command(command)
        destination_error = check_push_destination(argv, current_cwd())
        if destination_error:
            safety_check = {"blocked": True, "reason": destination_error}

        # Blocked commands cannot be overridden
        if safety_check.get("blocked"):
            return json.dumps(
                {
                    "error": True,
                    "blocked": True,
                    "message": safety_check["reason"],
                    "command": f"git {command}",
                    "suggestion": "If you really need to do this, use execute_bash directly with extreme caution.",
                },
                indent=2,
            )

        # Dangerous commands need explicit permission
        if safety_check.get("dangerous") and not allow_dangerous:
            warnings = safety_check.get("warnings", [])

            # Special handling for amend - add extra context
            if any(w["type"] == "amend" for w in warnings):
                amend_check = check_amend_safety()
                if not amend_check["safe"]:
                    warnings.extend(
                        [
                            {"type": "amend_context", "message": issue}
                            for issue in amend_check["issues"]
                        ]
                    )

            return json.dumps(
                {
                    "error": True,
                    "requires_confirmation": True,
                    "message": "This command has potential risks",
                    "warnings": warnings,
                    "command": f"git {command}",
                    "next_step": "To proceed, call git_safe with allow_dangerous=True and provide a reason explaining why this is intentional.",
                },
                indent=2,
            )

        # If allowing dangerous operation, require reason
        if safety_check.get("dangerous") and allow_dangerous and not reason:
            return json.dumps(
                {
                    "error": True,
                    "message": "When using allow_dangerous=True, you must provide a reason",
                    "command": f"git {command}",
                    "example": f'git_safe(command="{command}", allow_dangerous=True, reason="Explanation here")',
                },
                indent=2,
            )

        # Execute the command
        try:
            result = _run_git(
                argv,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=current_cwd(),
            )

            output = {
                "success": result.returncode == 0,
                "command": f"git {command}",
                "stdout": result.stdout.strip() if result.stdout else "",
                "stderr": result.stderr.strip() if result.stderr else "",
                "return_code": result.returncode,
            }

            # Add warning acknowledgment if dangerous command was allowed
            if safety_check.get("dangerous") and allow_dangerous:
                output["warning_acknowledged"] = True
                output["reason_provided"] = reason

            return json.dumps(output, indent=2)

        except subprocess.TimeoutExpired:
            return json.dumps(
                {
                    "error": True,
                    "message": f"Command timed out after 60 seconds: git {command}",
                    "suggestion": "The command may be waiting for input or running a long operation",
                },
                indent=2,
            )
        except FileNotFoundError:
            return json.dumps(
                {
                    "error": True,
                    "message": "Git is not installed or not in PATH",
                    "suggestion": "Install git and ensure it's available in your system PATH",
                },
                indent=2,
            )
        except Exception as e:
            return json.dumps(
                {
                    "error": True,
                    "message": f"Error executing git command: {str(e)}",
                    "command": f"git {command}",
                },
                indent=2,
            )

    @mcp.tool()
    def git_status_safe() -> str:
        """Get comprehensive git status with safety information.

        Returns current branch, uncommitted changes, push/pull status,
        and any potential issues.

        Returns:
            JSON string with detailed repository status
        """
        try:
            status_info = {}

            # Get current branch
            branch_result = _run_git(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if branch_result.returncode == 0:
                status_info["branch"] = branch_result.stdout.strip()
                status_info["is_protected"] = (
                    status_info["branch"] in PROTECTED_BRANCHES
                )

            # Get status
            status_result = _run_git(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if status_result.returncode == 0:
                changes = (
                    status_result.stdout.strip().split("\n")
                    if status_result.stdout.strip()
                    else []
                )
                status_info["uncommitted_changes"] = len(changes)
                status_info["has_changes"] = len(changes) > 0
                if changes and changes[0]:
                    status_info["changed_files"] = changes[:10]  # First 10 files
                    if len(changes) > 10:
                        status_info["more_files"] = len(changes) - 10

            # Get ahead/behind status
            tracking_result = _run_git(
                ["git", "status", "-sb"], capture_output=True, text=True, timeout=10
            )
            if tracking_result.returncode == 0:
                status_line = tracking_result.stdout.split("\n")[0]
                if "ahead" in status_line:
                    match = re.search(r"ahead (\d+)", status_line)
                    if match:
                        status_info["commits_ahead"] = int(match.group(1))
                if "behind" in status_line:
                    match = re.search(r"behind (\d+)", status_line)
                    if match:
                        status_info["commits_behind"] = int(match.group(1))
                status_info["has_remote"] = (
                    "origin" in status_line or "[" in status_line
                )

            # Get last commit info
            log_result = _run_git(
                ["git", "log", "-1", "--format=%h %s (%an, %ar)"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if log_result.returncode == 0:
                status_info["last_commit"] = log_result.stdout.strip()

            # Safety warnings
            warnings = []
            if status_info.get("is_protected"):
                warnings.append(
                    f"On protected branch '{status_info['branch']}' - be careful with commits"
                )
            if status_info.get("commits_behind", 0) > 0:
                warnings.append(
                    f"Branch is {status_info['commits_behind']} commits behind remote - consider pulling"
                )
            if (
                status_info.get("has_changes")
                and status_info.get("commits_ahead", 0) > 0
            ):
                warnings.append(
                    "You have both uncommitted changes and unpushed commits"
                )

            status_info["warnings"] = warnings
            status_info["success"] = True

            return json.dumps(status_info, indent=2)

        except subprocess.TimeoutExpired:
            return json.dumps(
                {"error": True, "message": "Git status command timed out"}, indent=2
            )
        except Exception as e:
            return json.dumps(
                {"error": True, "message": f"Error getting git status: {str(e)}"},
                indent=2,
            )

    @mcp.tool()
    def git_commit_safe(
        message: str,
        add_all: bool = False,
        add_files: str = "",
        amend: bool = False,
        allow_empty: bool = False,
        allow_dangerous: bool = False,
        reason: str = "",
    ) -> str:
        """Safely create a git commit with validations.

        This tool provides a safer way to create commits with built-in
        checks and validations.

        CONFIRMATION FLOW: an unsafe amend returns requires_confirmation=True.
        Do not retry blindly — explain the risk to the user, get their approval,
        then call again with allow_dangerous=True and a reason.

        Args:
            message: Commit message (required)
            add_all: If True, stages all changes (git add -A) before commit
            add_files: Space-separated list of specific files to add before commit
            amend: If True, amends the last commit (with safety checks)
            allow_empty: If True, allows creating empty commits
            allow_dangerous: Set to True to proceed with an unsafe amend (requires reason)
            reason: Required explanation when allow_dangerous=True

        Returns:
            JSON string with commit result or safety warnings

        Examples:
            git_commit_safe(message="Add new feature")
            git_commit_safe(message="Fix bug", add_all=True)
            git_commit_safe(message="Update docs", add_files="README.md docs/")
        """
        if not message or not message.strip():
            return json.dumps(
                {"error": True, "message": "Commit message is required"}, indent=2
            )

        try:
            results = []

            # Amend safety is checked BEFORE staging: this branch can refuse the
            # call, and a refusal that had already run `git add` would leave the
            # index mutated with nothing committed — the user declines and their
            # staging area silently changed anyway.
            if amend:
                amend_check = check_amend_safety()
                if not amend_check["safe"] and not allow_dangerous:
                    return json.dumps(
                        {
                            "error": True,
                            "requires_confirmation": True,
                            "message": "Amending this commit may cause issues",
                            "issues": amend_check["issues"],
                            "branch": amend_check["branch"],
                            "is_pushed": amend_check["is_pushed"],
                            "suggestion": "If the commit has been pushed, you'll need to force push after amending. Consider creating a new commit instead.",
                            "next_step": "To proceed, call git_commit_safe with allow_dangerous=True and provide a reason explaining why this is intentional.",
                        },
                        indent=2,
                    )
                if not amend_check["safe"] and allow_dangerous and not reason:
                    return json.dumps(
                        {
                            "error": True,
                            "message": "When using allow_dangerous=True, you must provide a reason",
                        },
                        indent=2,
                    )

            # Handle file staging
            if add_all:
                add_result = _run_git(
                    ["git", "add", "-A"], capture_output=True, text=True, timeout=30
                )
                results.append(
                    {
                        "step": "add_all",
                        "success": add_result.returncode == 0,
                        "output": (
                            add_result.stderr.strip()
                            if add_result.stderr
                            else "All changes staged"
                        ),
                    }
                )
            elif add_files:
                # shlex, not split(): a quoted path with spaces must stay one
                # argument ("docs/my notes.md") instead of becoming two.
                try:
                    files = shlex.split(add_files)
                except ValueError as e:
                    return json.dumps(
                        {
                            "error": True,
                            "message": f"Could not parse add_files ({e}). Check the quoting.",
                        },
                        indent=2,
                    )
                add_result = _run_git(
                    ["git", "add"] + files, capture_output=True, text=True, timeout=30
                )
                results.append(
                    {
                        "step": "add_files",
                        "success": add_result.returncode == 0,
                        "files": files,
                        "output": (
                            add_result.stderr.strip()
                            if add_result.stderr
                            else "Files staged"
                        ),
                    }
                )

            # Build commit command
            commit_cmd = ["git", "commit", "-m", message]
            if amend:
                commit_cmd.append("--amend")
            if allow_empty:
                commit_cmd.append("--allow-empty")

            # Execute commit
            commit_result = _run_git(
                commit_cmd, capture_output=True, text=True, timeout=30
            )

            if commit_result.returncode == 0:
                # Get the new commit hash
                hash_result = _run_git(
                    ["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                commit_hash = (
                    hash_result.stdout.strip()
                    if hash_result.returncode == 0
                    else "unknown"
                )

                return json.dumps(
                    {
                        "success": True,
                        "message": "Commit created successfully",
                        "commit_hash": commit_hash,
                        "commit_message": message,
                        "amended": amend,
                        "steps": results,
                        "output": commit_result.stdout.strip(),
                    },
                    indent=2,
                )
            else:
                error_msg = commit_result.stderr.strip() or commit_result.stdout.strip()

                # Provide helpful suggestions based on common errors
                suggestions = []
                if "nothing to commit" in error_msg.lower():
                    suggestions.append(
                        "No changes are staged. Use add_all=True or add_files='...' to stage changes first."
                    )
                if "please tell me who you are" in error_msg.lower():
                    suggestions.append(
                        "Git user not configured. Run: git config --global user.name 'Your Name' && git config --global user.email 'your@email.com'"
                    )

                return json.dumps(
                    {
                        "error": True,
                        "message": "Commit failed",
                        "error_output": error_msg,
                        "suggestions": suggestions,
                        "steps": results,
                    },
                    indent=2,
                )

        except subprocess.TimeoutExpired:
            return json.dumps(
                {"error": True, "message": "Commit command timed out"}, indent=2
            )
        except Exception as e:
            return json.dumps(
                {"error": True, "message": f"Error creating commit: {str(e)}"}, indent=2
            )
