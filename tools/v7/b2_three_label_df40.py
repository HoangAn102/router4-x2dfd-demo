"""V7 B2 rule (owner): enable P0 three-label (t_low/t_high from DEV) only if on >= 6/8 DF40 sets BOTH
"real called Fake" and "fake called Real" do not increase vs two labels at t = 0.4610168.
Reads eval_runs/v6/fpr_op/metrics.csv (frame level, P0); writes eval_runs/v7/b2_three_label/{tables.md,decision.json}.
Note: with t_low < 0.4610168 < t_high both error rates cannot increase (by construction); the cost is the UNCERTAIN share.
"""
import json
from pathlib import Path
import pandas as pd

DF40 = ["CollabDiff", "MidJourney", "deepfacelab", "heygen", "stargan", "starganv2", "styleclip", "whichfaceisreal"]
SEEN = ["CDF", "DFDC", "DFDCP_val", "FFPP_test", "DFF_test"]
src = Path("/home/aiotlab/hoangan/eval_runs/v6/fpr_op/metrics.csv")
out = Path("/home/aiotlab/hoangan/eval_runs/v7/b2_three_label"); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(src); d = d[(d.level == "frame") & (d.system == "P0")]
p = d.pivot_table(index="dataset", columns="metric", values="value") * 100
cols = {"fpr_youden": "thật→Giả 2 nhãn", "3l_real_as_fake": "thật→Giả 3 nhãn", "fnr_youden": "giả→Thật 2 nhãn",
        "3l_fake_as_real": "giả→Thật 3 nhãn", "3l_uncertain_real": "Không chắc (thật)", "3l_uncertain_fake": "Không chắc (giả)", "3l_uncertain": "Không chắc (tất cả)"}
ok = {s: bool(p.loc[s, "3l_real_as_fake"] <= p.loc[s, "fpr_youden"] and p.loc[s, "3l_fake_as_real"] <= p.loc[s, "fnr_youden"]) for s in DF40}
n_ok = sum(ok.values())
lines = ["# B2 — ba nhãn P0 trên DF40 (frame, %; nguồn `eval_runs/v6/fpr_op/metrics.csv`)", "",
         "t_low = 0,11757214 (FNR_DEV 5%), t_high = 0,8976953 (FPR_DEV 5%); 2 nhãn tại t = 0,4610168 (Youden DEV).", "",
         "| Tập | " + " | ".join(cols.values()) + " | không tăng cả hai |", "|---" * (len(cols) + 2) + "|"]
for s in DF40 + SEEN:
    lines.append(f"| {s}{' (DF40)' if s in DF40 else ' (đã thấy)'} | " + " | ".join(f"{p.loc[s, c]:.1f}" for c in cols) + f" | {'✔' if ok.get(s, True) else '✘'} |")
lines += ["", f"**Luật B2:** {n_ok}/8 tập DF40 đạt ⇒ {'BẬT' if n_ok >= 6 else 'KHÔNG bật'} ba nhãn.",
          "Ghi chú: vì t_low < 0,461 < t_high nên hai tỉ lệ lỗi không thể tăng; cái giá là tỉ lệ Không chắc (cột cuối)."]
(out / "tables.md").write_text("\n".join(lines) + "\n")
(out / "decision.json").write_text(json.dumps({"df40_pass": ok, "n_pass": n_ok, "enable": n_ok >= 6, "source": str(src)}, indent=1))
print("\n".join(lines))
