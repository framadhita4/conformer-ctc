import argparse

import sentencepiece.sentencepiece_model_pb2 as sp_pb2
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-i",
        "--input",
    )
    parser.add_argument(
        "-o",
        "--output",
    )
    return parser.parse_args()

def convert_tokenizer(model_path, output_dir):
  # 1. Read SentencePiece BPE proto
  proto = sp_pb2.ModelProto()
  with open(model_path, "rb") as f:
      proto.ParseFromString(f.read())

  vocab = {piece.piece: idx for idx, piece in enumerate(proto.pieces)}

  # Reconstruct BPE merges in SentencePiece priority order (highest score first)
  # Piece type 1 = NORMAL (excludes <blank>, <unk>, control tokens)
  merges = []
  bpe_pieces = sorted(
      [(idx, p.piece, p.score) for idx, p in enumerate(proto.pieces) if p.type == 1 and len(p.piece) > 1],
      key=lambda x: x[2],
      reverse=True,
  )
  for _, token, _ in bpe_pieces:
      # Find the split (left, right) already in vocab with highest combined score
      best_pair = None
      best_score = float("-inf")
      for split_idx in range(1, len(token)):
          left, right = token[:split_idx], token[split_idx:]
          if left in vocab and right in vocab:
              score = proto.pieces[vocab[left]].score + proto.pieces[vocab[right]].score
              if score > best_score:
                  best_score = score
                  best_pair = (left, right)
      if best_pair is not None:
          merges.append(best_pair)

  # 2. Build Fast Tokenizer with Metaspace (▁) pre-tokenizer & decoder
  fast_backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
  fast_backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
  fast_backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")

  # 3. Wrap & save as Hugging Face tokenizer.json + tokenizer_config.json
  hf_tokenizer = PreTrainedTokenizerFast(
      tokenizer_object=fast_backend,
      unk_token="<unk>",
      pad_token="<blank>",
      bos_token=None,
      eos_token=None,
  )
  hf_tokenizer.save_pretrained(output_dir)
  return output_dir

def main() -> None:
    args = parse_args()
    out_path = convert_tokenizer(args.input, args.output)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()