# Security, Privacy & Research-Boundary Policy

## Scope
This repository contains clean, sanitized scientific software, architecture modules, declarative configurations, synthetic smoke tests, documentation, diagrams, and approved summary evidence.

## Strictly Excluded Artifacts
The following items must **never** be committed to this public repository or pushed to public branches/PRs:
- API tokens, SSH keys, `.env` files, or cloud credentials.
- Private filesystem paths, host identifiers, or internal coordination/Drive URLs.
- Sealed or protected evaluation splits (`RESERVE23`, `HELDOUT50`, `EXCLUDED13`, `S3P DEV8/TEST8`).
- Third-party model weights (e.g., Kandinsky 2.2 Prior/Decoder weights are referenced strictly by pinned upstream Hugging Face revisions, never bundled).
- Third-party video corpora or derived embeddings without explicit redistribution clearance (e.g., TGIF / `500_1`).

## Reporting
If you identify a potential rights, privacy, or security issue in any published file, please open a minimal issue or contact the repository maintainer directly. Confirmed issues trigger immediate containment and documented withdrawal.
