# Sample corpus

`peps/` holds 20 Python Enhancement Proposals copied from
[github.com/python/peps](https://github.com/python/peps) (`peps/` folder, main branch).
Each PEP is placed in the public domain or under the CC0-1.0-Universal license,
as stated at the end of every file.

To use your own documents, point `GQA_CORPUS_DIR` at a folder of `.md`, `.rst`
or `.txt` files and run `gqa ingest`. Then write golden questions for them in
`evals/golden.jsonl`.
