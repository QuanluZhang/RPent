# `rpent-cli`

Offline, zero-dependency launcher for the unified `rpent` CLI. It uses an
in-tree PEP 517 backend (`requires = []`), so installing it requires zero
network access and works before any robot virtual environment exists.

## Install (once)

```bash
uv tool install ./cli
```

Or run without installing globally:

```bash
uvx --from ./cli rpent <command> [options]
```

> Do not run `pip install ./cli` inside an RPent virtual environment — that
> environment already provides the full `rpent` command.

Command logic runs directly from your active RPent checkout (`rpent/cli/entry.py`)
or `RPENT_REPO_ROOT`, so normal `git pull` updates take effect immediately;
you only need to reinstall `./cli` when files under `cli/` change.
