#!/usr/bin/env python3
"""Print one original full-prefix prompt by ID from compact Parquet + raw transcript JSONL."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pyarrow.parquet as pq

def reconstruct_prompt(transcript_text: str, prompt_end_char_offset: int) -> str:
    offset=int(prompt_end_char_offset)
    if not 0 <= offset <= len(transcript_text):
        raise ValueError(f"Character offset {offset} outside transcript length {len(transcript_text)}")
    return transcript_text[:offset]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--prompt-id",required=True)
    ap.add_argument("--compact",type=Path,default=Path(__file__).resolve().parent/"horizon_prompts_compact.parquet")
    ap.add_argument("--transcripts",type=Path,default=Path(__file__).resolve().parent/"wilson_raw_transcripts.jsonl")
    args=ap.parse_args()
    table=pq.read_table(args.compact,columns=["unique_prompt_id","transcript_id","prompt_end_char_offset"])
    selected=table.filter(table["unique_prompt_id"]==args.prompt_id)
    if selected.num_rows!=1: raise SystemExit(f"Expected one matching prompt ID, found {selected.num_rows}")
    row=selected.to_pylist()[0]
    with args.transcripts.open(encoding="utf-8") as f:
        for line in f:
            rec=json.loads(line); tid=f"{rec['study']}::{rec['experiment']}::{rec['participant']}"
            if tid==row["transcript_id"]:
                print(reconstruct_prompt(rec["text"],row["prompt_end_char_offset"]),end="")
                return
    raise SystemExit(f"Transcript not found: {row['transcript_id']}")

if __name__=="__main__":main()
