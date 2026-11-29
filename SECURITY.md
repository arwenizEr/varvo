# Security policy

Varvo is in early development (format v0.1, a draft). There are no releases yet, so fixes go to the `main` branch.

## Reporting a vulnerability

Please report security problems privately, not in a public issue: use **"Report a vulnerability"** on this repository's GitHub **Security** tab. Include what you found, how to reproduce it (a store file or a short script is ideal), and what an attacker could do with it.

You'll get a reply within 7 days. A fix is made in private, then released with a note on what was affected, crediting you unless you'd rather not be named.

## Scope

What Varvo defends against, and what it doesn't, is in [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md). In short:
- **Within scope:** a stored memory's trust being raised or bypassed; less trusted content overwriting more trusted content; a crafted store file that crashes Varvo, makes it read or write outside the store, or makes it lose acknowledged data; deleted content surviving the purge.
- **Out of scope:** anyone who can already read and write the store folder (they are trusted with all of it), the content of memories themselves (Varvo stores text; it doesn't judge it), and encryption at rest, which isn't built yet.

The known gaps are listed in the threat model, under "Not defended".
