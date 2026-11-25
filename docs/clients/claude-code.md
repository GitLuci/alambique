# Alambique + Claude Code

Claude Code is covered by the **passive collector** (full fidelity, zero token cost). The
MCP server is optional here; it is for annotation (`tag_golden`) and lookup
(`search_dataset`) from inside a session.

## 1. Install

```
git clone <this repository> && cd alambique
python -m venv .venv
.venv/bin/pip install -e .          # Windows: .venv\Scripts\pip install -e .
```

## 2. Passive ingestion (the primary source)

A full, idempotent scan: run it whenever you like, it never duplicates anything.

```
alambique ingest --all
alambique stats
alambique search "that timezone bug"
```

### SessionEnd hook (near real time)

Add this to `~/.claude/settings.json` to ingest each session when it ends:

```json
{
  "hooks": {
    "SessionEnd": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "alambique ingest --session \"$CLAUDE_TRANSCRIPT_PATH\""
          }
        ]
      }
    ]
  }
}
```

The `--all` scan remains the safety net for sessions the hook misses.

### Merging stores from several machines

```
alambique ingest --from /path/to/other/alambique.db
```

The other file is opened read-only; a snapshot of the destination is taken first (skip it
with `--no-backup`), and dedup is by content, so running it twice imports nothing new.

## 3. MCP (annotation and lookup in a session)

```
claude mcp add alambique -- alambique mcp
```

Generate the rules snippet and paste it into your `CLAUDE.md`:

```
alambique rules claude-code
```

After that, "save this exchange" in a session becomes `tag_golden`, and you can ask "what
have I already solved that looks like this?" (`search_dataset`) without leaving the
conversation.

## Where the data lives

Everything is in `~/.alambique/` (override with the `ALAMBIQUE_HOME` variable). Backup =
copy the folder.
