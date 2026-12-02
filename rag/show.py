# rag/show.py  (P06 on)
# Run from the repo root:  uv run python -m rag.show p0028                (one passage, in full)
#                     or:  uv run python -m rag.show p0028 p0345 c00012   (several, passages or chunks)
# A search result shows only the first 70 characters of a passage. This prints the whole text of the ones you name,
# with the id and the word count above each, so you can read what a result really says.
import sys

from rag.corpus import load_passages

# In: a list of ids such as "p0028" or "c00012".  Out: nothing. Prints each one's id, word count and full text.
def show(ids):
    passages = {p["id"]: p for p in load_passages()}
    chunks = None                                   # the chunks are built only if a chunk id is asked for
    for unit_id in ids:
        if unit_id.startswith("c"):
            if chunks is None:
                from rag.chunking import load_chunks        # chunks exist from P09 on, with your SIZE and OVERLAP
                chunks = {c["id"]: c for c in load_chunks()}
            unit = chunks.get(unit_id)
            last = f"c{len(chunks) - 1:05d}"
        else:
            unit = passages.get(unit_id)
            last = f"p{len(passages) - 1:04d}"
        if unit is None:
            print(f"{unit_id}: no such id. The last one is {last}.")
            print()
            continue
        print(f"{unit['id']}  ({len(unit['text'].split())} words)")
        print(unit["text"])
        print()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: uv run python -m rag.show p0028 [more ids, passages or chunks]")
        sys.exit(1)
    show(sys.argv[1:])
