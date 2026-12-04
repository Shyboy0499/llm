"""The interactive pages run the model in JavaScript (docs/explainer/tinygpt.js).
Check it computes what PyTorch computes, for every architecture. Needs node;
skipped without it. Run: python -m unittest tests.test_explainer_js"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from tinygpt import GPT, GPTConfig  # noqa: E402

JS = ROOT / "docs" / "explainer" / "tinygpt.js"
RUN = """
global.window = global;
const [modelFile, jsFile, ids] = process.argv.slice(-3);
require(modelFile);
const TinyGPT = require(jsFile);
const m = new TinyGPT(window.TINYGPT_MODEL);
const a = m.analyze(m.decode(JSON.parse(ids)));
console.log(JSON.stringify({logits: a.logitsAt.map(l => Array.from(l)),
                            routes: a.routes.map(r => r.map(b => b.experts))}));
"""

ARCHS = {
    "gpt2 block": dict(),
    "modern block": dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False),
    "modern + GQA": dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False, n_kv_head=2),
    "modern + MoE": dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False, moe_experts=4, moe_top_k=2),
    "MoE + shared expert": dict(norm="rmsnorm", mlp="swiglu", pos="rope", bias=False,
                                moe_experts=4, moe_top_k=2, moe_shared=1),
}


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TestJavaScriptModel(unittest.TestCase):
    def test_same_predictions_and_routing_as_pytorch(self):
        from export_explainer import pack_weights
        chars = list("abcdefghij ")
        ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]
        for name, extra in ARCHS.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(0)
                cfg = GPTConfig(vocab_size=len(chars), block_size=32, n_layer=2, n_head=4, n_embd=32,
                                dropout=0.0, **extra)
                model = GPT(cfg).eval()
                # make the router decisions clear-cut, so 16-bit weights can't flip them
                for block in model.blocks:
                    if hasattr(block.mlp, "router"):
                        block.mlp.router.weight.data *= 8
                with torch.no_grad():
                    logits, _, _ = model(torch.tensor([ids]))
                payload = {"config": cfg.to_dict(), "chars": chars, "weights": pack_weights(model)}
                model_js = Path(tmp) / "model.js"
                model_js.write_text("window.TINYGPT_MODEL = " + json.dumps(payload) + ";")
                out = subprocess.run(["node", "-e", RUN, "--", str(model_js), str(JS), json.dumps(ids)],
                                     capture_output=True, text=True, check=True)
                js = json.loads(out.stdout)
                diff = (torch.tensor(js["logits"]) - logits[0]).abs().max().item()
                self.assertLess(diff, 0.02, f"{name}: logits differ by {diff}")
                if cfg.moe_experts:
                    torch_routes = [[b.mlp.last_choice[0, t].tolist() for b in model.blocks] for t in range(len(ids))]
                    self.assertEqual(js["routes"], torch_routes)


if __name__ == "__main__":
    unittest.main()
