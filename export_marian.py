"""Xuất model Marian (HachimiMT-60-zh-vi) sang encoder.onnx, decoder.onnx (int8) và tok.tsv cho app.
Dùng: python export_marian.py <thư mục model đã tải> <thư mục ra> [câu mẫu...]"""
import sys, json, os, unicodedata
import torch, onnxruntime as ort
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import MarianMTModel

src, out, *samples = sys.argv[1:]
samples = samples or ["你好，欢迎来到青云镇。", "魔能挂坠", "林动握紧拳头，眼中闪过一丝寒芒。", "这把剑是用千年寒铁打造的。", "再见"]
os.makedirs(out, exist_ok=True)
m = MarianMTModel.from_pretrained(src).eval().float()
cfg = m.config

# ---- tok.tsv: piece<TAB>id<TAB>điểm (điểm lấy từ source.spm, trống nếu piece không có trong đó)
sp = spm.SentencePieceProcessor(model_file=f"{src}/source.spm")
proto = pb.ModelProto(); proto.ParseFromString(open(f"{src}/source.spm", "rb").read())
assert proto.trainer_spec.model_type == pb.TrainerSpec.BPE, "source.spm không phải BPE: Tok của app chưa hỗ trợ"
norm = "identity" if proto.normalizer_spec.name == "identity" else "nfkc"
vocab = json.load(open(f"{src}/vocab.json", encoding="utf-8"))
score = {sp.id_to_piece(i): sp.get_score(i) for i in range(sp.get_piece_size())}
with open(f"{out}/tok.tsv", "w", encoding="utf-8") as f:
    for k, v in (("unk", vocab["<unk>"]), ("eos", cfg.eos_token_id), ("pad", cfg.pad_token_id), ("norm", norm)):
        f.write(f"\u0001{k}\t{v}\n")
    for p, i in sorted(vocab.items(), key=lambda x: x[1]):
        s = score.get(p)
        f.write(f"{p}\t{i}\t{'' if s is None or p.startswith('<') else s}\n")

# ---- encoder, decoder: ids -> h; ids, h -> logits của token kế tiếp (không cache, như Moxhi)
class Enc(torch.nn.Module): # m phải là module con, nếu không trọng số thành Constant chứ không phải initializer và không lượng tử hóa được
    def __init__(s): super().__init__(); s.m = m
    def forward(s, ids): return s.m.model.encoder(input_ids=ids).last_hidden_state
class Dec(torch.nn.Module):
    def __init__(s): super().__init__(); s.m = m
    def forward(s, ids, h):
        o = s.m.model.decoder(input_ids=ids, encoder_hidden_states=h).last_hidden_state[:, -1]
        return s.m.lm_head(o) + s.m.final_logits_bias[0]
ids = torch.tensor([[11, 12, 13, cfg.eos_token_id]]); h = Enc()(ids)
kw = dict(opset_version=17, dynamo=False)
torch.onnx.export(Enc(), (ids,), f"{out}/enc32.onnx", input_names=["ids"], output_names=["h"], dynamic_axes={"ids": {0: "b", 1: "l"}, "h": {0: "b", 1: "l"}}, **kw)
torch.onnx.export(Dec(), (torch.tensor([[cfg.pad_token_id, 5]]), h), f"{out}/dec32.onnx", input_names=["ids", "h"], output_names=["logits"],
                  dynamic_axes={"ids": {0: "b", 1: "t"}, "h": {0: "b", 1: "l"}, "logits": {0: "b"}}, **kw)
for a, b in (("enc32", "encoder"), ("dec32", "decoder")):
    quantize_dynamic(f"{out}/{a}.onnx", f"{out}/{b}.onnx", weight_type=QuantType.QInt8)
    os.remove(f"{out}/{a}.onnx")
    print(b, os.path.getsize(f"{out}/{b}.onnx") // 2**20, "MB")

# ---- đối chiếu: token (Python BPE như Kotlin) và dịch tham lan int8 với HF fp32
def tok(t):
    c = list("▁" + "▁".join((t if norm == "identity" else unicodedata.normalize("NFKC", t)).split()))
    while True:
        b = min(((-score[c[i] + c[i + 1]], i) for i in range(len(c) - 1) if score.get(c[i] + c[i + 1]) is not None), default=None)
        if b is None: break
        c[b[1]:b[1] + 2] = [c[b[1]] + c[b[1] + 1]]
    return [vocab.get(x, vocab["<unk>"]) for x in c] + [cfg.eos_token_id]
E, D = (ort.InferenceSession(f"{out}/{n}.onnx") for n in ("encoder", "decoder"))
inv = {i: p for p, i in vocab.items()}
bad = 0
with open(f"{out}/golden.txt", "w", encoding="utf-8") as g:
    for t in samples:
        want = sp.encode(t) + [cfg.eos_token_id]; mine = tok(t); bad += want != mine
        hf = m.generate(torch.tensor([want]), num_beams=4, max_new_tokens=100)[0].tolist()
        hh = E.run(None, {"ids": [mine]})[0]; y = [cfg.pad_token_id]
        for _ in range(100):
            n = int(D.run(None, {"ids": [y], "h": hh})[0][0].argmax())
            if n == cfg.eos_token_id: break
            y.append(n)
        f8 = "".join(inv.get(i, "?") for i in y[1:]).replace("▁", " ").strip()
        f32 = "".join(inv.get(i, "?") for i in hf if i not in (cfg.pad_token_id, cfg.eos_token_id)).replace("▁", " ").strip()
        g.write(f"{t}\n  ids {'OK' if want == mine else 'KHÁC'} {want}\n  fp32 beam4: {f32}\n  int8 greedy: {f8}\n")
        print(f"{t}\n  fp32: {f32}\n  int8: {f8}")
print("câu token khác SentencePiece:", bad, "/", len(samples))
