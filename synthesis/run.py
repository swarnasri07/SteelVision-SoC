"""Map the integrated design to Xilinx 7-series primitives using Yosys."""
from collections import Counter
import json
from pathlib import Path

from ml.data import ROOT
from simulation.rtl_runner import RTL, run, tool

OUTPUT = ROOT / "results"


def synthesize():
    yosys = tool("yosys")
    if yosys is None:
        raise RuntimeError("Yosys is unavailable. Run scripts/setup.ps1 or add Yosys to PATH.")
    OUTPUT.mkdir(exist_ok=True)
    files = " ".join(path.relative_to(ROOT).as_posix() for path in RTL)
    # Keep generated netlists and logs separate from the source RTL.
    script = (
        f"read_verilog -sv {files}; "
        "synth_xilinx -family xc7 -top steelvision_top -noiopad -noclkbuf -flatten; "
        "check -assert; write_json results/xc7-netlist.json"
    )
    version = run([yosys, "-V"]).strip()
    log_path = OUTPUT / "synthesis.log"
    run([yosys, "-Q", "-T", "-l", log_path, "-p", script], timeout=300)
    netlist = json.loads((OUTPUT / "xc7-netlist.json").read_text())
    top = netlist["modules"]["steelvision_top"]
    primitives = Counter(cell["type"] for cell in top["cells"].values() if not cell["type"].startswith("$"))
    report = {
        "target": "Xilinx 7-series primitive mapping",
        "tool": version,
        "top": "steelvision_top",
        "total_primitives": sum(primitives.values()),
        "lut_count": sum(primitives[f"LUT{n}"] for n in range(1, 7)),
        "flip_flops": sum(n for cell, n in primitives.items() if cell.startswith("FD")),
        "dsp": sum(n for cell, n in primitives.items() if cell.startswith("DSP")),
        "block_ram": sum(n for cell, n in primitives.items() if cell.startswith("RAMB")),
        "distributed_ram": sum(n for cell, n in primitives.items()
                               if cell.startswith("RAM") and not cell.startswith("RAMB")),
        "primitives": dict(sorted(primitives.items())),
        "timing": None,
    }
    (OUTPUT / "synthesis.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(synthesize(), indent=2))
