# Archived: do not quote

Collected 2026-11-30 with prompt version v1, before two evaluation flaws were fixed:

1. Tool order was reshuffled entirely when the catalog changed size, so before/after comparisons
   included order noise (0 of 234 sampled orders matched for the shared tools).
2. Some requests omitted identifiers or content a tool requires, so "look it up first" scored as wrong.

Superseded by the v2 runs in the parent folder.
